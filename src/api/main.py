
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from src.api.member3_routes import router as member3_router
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.signal_processing.member2_service import (
    process_member2_measurement,
)
from src.signal_processing.roi_extractor import extract_video_rois


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".avi",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}

app = FastAPI(
    title="PulseGuard API",
    description="Camera-based heart-rate signal-processing API.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(member3_router)

@app.middleware("http")
async def limit_analyze_upload_size(request, call_next):
    """Reject oversized analysis requests when their length is known."""
    if (
        request.method == "POST"
        and request.url.path == "/api/analyze"
    ):
        content_length = request.headers.get("content-length")

        if content_length:
            try:
                request_bytes = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )

            # Allow small multipart-form overhead.
            if request_bytes > MAX_UPLOAD_BYTES + 1024 * 1024:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            "Video upload is too large. "
                            "The maximum file size is 500 MiB."
                        )
                    },
                )

    return await call_next(request)


@app.get("/")
def root():
    return {
        "name": "PulseGuard API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "PulseGuard API",
        "face_landmarker_model_exists": MODEL_PATH.is_file(),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...)):
    """
    Upload a short video and process it with Member 2's pipeline.

    The response includes BPM estimates, confidence, signal data,
    adaptive recommendation, video metadata, and warnings.

    Uploaded videos are temporarily stored on disk and deleted after
    processing. The API does not permanently save uploaded videos.
    """
    start_time = time.perf_counter()
    temporary_path: Path | None = None

    try:
        filename = file.filename or "video"
        suffix = Path(filename).suffix.lower()

        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=(
                    "Unsupported video format. Use AVI, MP4, MOV, MKV, "
                    "or WEBM."
                ),
            )

        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Face landmark model not found: {MODEL_PATH}",
            )

        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Video is too large. The maximum size is 500 MiB.",
            )

        # Stream the uploaded file to temporary storage rather than
        # loading the entire video into Python memory.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="pulseguard_",
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            total_bytes = 0

            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Video is too large. "
                            "The maximum size is 500 MiB."
                        ),
                    )

                temporary_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded video is empty.",
            )

        # Face extraction and signal processing are CPU-bound.
        # Run them in a worker thread to avoid blocking the event loop.
        video_result = await run_in_threadpool(
            extract_video_rois,
            str(temporary_path),
            str(MODEL_PATH),
        )

        fps = float(video_result.fps)

        if fps <= 0:
            raise HTTPException(
                status_code=422,
                detail="The video has an invalid frame rate.",
            )

        roi_signals = video_result.roi_rgb_signals

        if not roi_signals:
            raise HTTPException(
                status_code=422,
                detail="No usable facial ROI signals were extracted.",
            )

        frame_count = int(video_result.frame_count)

        if frame_count <= 0:
            frame_count = min(len(signal) for signal in roi_signals)

        duration_seconds = frame_count / fps
        face_detection_rate = float(
            video_result.face_detection_rate
        )

        result = await run_in_threadpool(
            process_member2_measurement,
            roi_signals,
            fps=fps,
            face_detection_rate=face_detection_rate,
            duration_seconds=duration_seconds,
        )

        result.update({
            "ok": True,
            "filename": Path(filename).name,
            "frame_count": frame_count,
            "face_detection_rate": round(
                face_detection_rate, 4
            ),
            "extraction_warnings": list(
                video_result.warnings or []
            ),
            "processing_time_ms": round(
                (time.perf_counter() - start_time) * 1000.0,
                2,
            ),
        })

        return result

    except HTTPException:
        raise

    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The video could not be analyzed: {exc}",
        ) from exc

    except Exception as exc:
        # Keep the endpoint failure understandable during development.
        raise HTTPException(
            status_code=500,
            detail=f"Video analysis failed: {exc}",
        ) from exc

    finally:
        await file.close()

        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                # A cleanup failure should not obscure the API response.
                pass