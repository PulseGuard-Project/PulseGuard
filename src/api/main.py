"""PulseGuard API: video analysis, AI insight, website and Member 3 routes."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from src.api.member3_routes import router as member3_router
from src.insights import build_insight
from src.signal_processing.member2_service import process_member2_measurement
from src.signal_processing.roi_extractor import extract_video_rois

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024
WAVEFORM_POINTS = 300
ALLOWED_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm"}

app = FastAPI(
    title="PulseGuard API",
    description="Camera-based heart-rate estimation for wellness and research.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Member 3's original endpoints, now under /api/v3/
app.include_router(member3_router)


class InsightRequest(BaseModel):
    bpm: int | None = None
    accepted: bool
    quality_label: str = "poor"
    mode: str = "face"


def _quality_label(confidence):
    # Placeholder thresholds. The team must agree these with Member 2.
    if confidence is None:
        return "poor"
    if confidence >= 0.6:
        return "good"
    if confidence >= 0.3:
        return "fair"
    return "poor"


def to_dashboard_payload(result: dict, mode: str) -> dict:
    """Convert Member 2's output into the fields the website reads."""
    bpm = result.get("heart_rate_bpm")
    quality = _quality_label(result.get("confidence"))
    accepted = bpm is not None and quality != "poor"

    bvp = result.get("bvp_signal") or []
    step = max(1, len(bvp) // WAVEFORM_POINTS)
    waveform = [round(float(v), 4) for v in bvp[::step]]

    if accepted:
        message = (
            f"Research estimate. Signal quality: {quality}. "
            "This is not a medical reading."
        )
    elif bpm is None:
        message = "No pulse frequency was found. Keep still and try again."
    else:
        message = "The signal is too noisy to trust, so the BPM is hidden."

    return {
        "accepted": accepted,
        "bpm": round(float(bpm), 1) if accepted else None,
        "quality_label": quality,
        "message": message,
        "waveform": waveform,
        "ibi": result.get("ibi_ms") or [],
        "hrv": None,      # filled in when Member 3's HRV module is connected
        "stress": None,   # filled in when Member 3's stress module is connected
        "mode": mode,
        "engine": "member2-pipeline",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "PulseGuard API",
        "face_landmarker_model_exists": MODEL_PATH.is_file(),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
    }


@app.middleware("http")
async def limit_analyze_upload_size(request, call_next):
    """Reject oversized analysis requests when their length is known."""
    if request.method == "POST" and request.url.path == "/api/analyze":
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                request_bytes = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
            if request_bytes > MAX_UPLOAD_BYTES + 1024 * 1024:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Video upload is too large. The maximum is 500 MiB."},
                )
    return await call_next(request)


@app.post("/api/analyze")
async def analyze_video(file: UploadFile = File(...), mode: str = Form("face")):
    """Upload a short video and run Member 2's pipeline."""
    start_time = time.perf_counter()
    temporary_path: Path | None = None

    try:
        filename = file.filename or "video"
        suffix = Path(filename).suffix.lower()

        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail="Unsupported video format. Use AVI, MP4, MOV, MKV, or WEBM.",
            )
        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Face landmark model not found: {MODEL_PATH}",
            )

        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="pulseguard_", suffix=suffix, delete=False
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
                        detail="Video is too large. The maximum is 500 MiB.",
                    )
                temporary_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded video is empty.")

        video_result = await run_in_threadpool(
            extract_video_rois, str(temporary_path), str(MODEL_PATH)
        )

        fps = float(video_result.fps)
        if fps <= 0:
            raise HTTPException(status_code=422, detail="The video has an invalid frame rate.")

        roi_signals = video_result.roi_rgb_signals
        if not roi_signals:
            raise HTTPException(status_code=422, detail="No usable facial ROI signals were extracted.")

        frame_count = int(video_result.frame_count)
        if frame_count <= 0:
            frame_count = min(len(signal) for signal in roi_signals)

        result = await run_in_threadpool(
            process_member2_measurement,
            roi_signals,
            fps=fps,
            face_detection_rate=float(video_result.face_detection_rate),
            duration_seconds=frame_count / fps,
        )

        payload = to_dashboard_payload(result, mode)
        payload.update({
            "ok": True,
            "filename": Path(filename).name,
            "frame_count": frame_count,
            "face_detection_rate": round(float(video_result.face_detection_rate), 4),
            "extraction_warnings": list(video_result.warnings or []),
            "processing_time_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
        })
        return payload

    except HTTPException:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=f"The video could not be analyzed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}") from exc
    finally:
        await file.close()
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


@app.post("/api/insights")
async def insights(req: InsightRequest):
    """Plain-language explanation for the website's AI card."""
    return await run_in_threadpool(build_insight, req.model_dump())


# Website. Must stay LAST so the API routes above take priority.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
