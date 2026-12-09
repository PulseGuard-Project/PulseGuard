/*
 * Measurement flow: choose a method, open the camera (or the upload panel),
 * record for 30 seconds (stop early after 10), then analyse the video.
 * Every control is drawn from one state value, so the buttons never disagree.
 */
import { analyseVideo, ApiError } from "../core/api.js";
import { getState, setState } from "../core/store.js";
import { $, $$, el, toast } from "../core/utils.js";
import { initCameraPermission, setCameraStatus } from "./camera-permission.js";
import { fetchInsightFor, showResult } from "./dashboard.js";
import { saveMeasurement } from "./history.js";

const RECORD_SECONDS = 30;
const MIN_SECONDS = 10;
const MAX_BYTES = 500 * 1024 * 1024;
const RING_LENGTH = 326.73;
const LOCAL_HOSTS = ["localhost", "127.0.0.1"];

const TITLES = { face: "Face scan", finger: "Fingertip scan", upload: "Upload video" };
const STATUS_LABELS = { idle: "Camera off", ready: "Ready", recording: "Recording", analysing: "Analysing" };
const CHECKLISTS = {
  face: [
    "Face the camera in even, front-facing light",
    "Keep your face inside the guide",
    "Sit still and breathe normally",
    "Keep bright light out of the background",
  ],
  finger: [
    "Turn on the flash (automatic on most phones)",
    "Cover the rear lens fully with a fingertip",
    "Press gently and keep your hand still",
    "Rest your hand on a table",
  ],
  upload: [
    "Use a 10 to 30 second clip",
    "Face the camera in steady, even light",
    "Choose the matching video type below",
  ],
};

const dom = {};
let stream = null;
let recorder = null;
let chunks = [];
let startedAt = 0;
let frameId = 0;
let noVideoTimer = 0;
let cameraOk = false;

export function initScanner() {
  dom.stage = $("#stage");
  dom.video = $("#camera");
  dom.guide = $("#guide");
  dom.chip = $("#stageChip");
  dom.analysing = $("#analysing");
  dom.uploadPanel = $("#uploadPanel");
  dom.dropzone = $("#dropzone");
  dom.fileInput = $("#fileInput");
  dom.uploadType = $("#uploadType");
  dom.title = $("#scanTitle");
  dom.checklist = $("#checklist");
  dom.ring = $("#ring");
  dom.timer = $("#timerText");
  dom.status = $("#scanStatus");
  dom.startBtn = $("#startBtn");
  dom.stopBtn = $("#stopBtn");
  dom.cancelBtn = $("#cancelBtn");

  initCameraPermission({
    onRequest: () => openCamera(),
    onUpload: () => selectMethod("upload"),
  });

  $$("[data-method]").forEach((button) =>
    button.addEventListener("click", () => selectMethod(button.dataset.method))
  );
  dom.startBtn.addEventListener("click", startRecording);
  dom.stopBtn.addEventListener("click", stopRecording);
  dom.cancelBtn.addEventListener("click", cancel);

  dom.dropzone.addEventListener("click", () => dom.fileInput.click());
  dom.fileInput.addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) handleFile(file);
  });
  ["dragenter", "dragover"].forEach((type) =>
    dom.dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dom.dropzone.classList.add("is-over");
    })
  );
  dom.dropzone.addEventListener("dragleave", () => dom.dropzone.classList.remove("is-over"));
  dom.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dom.dropzone.classList.remove("is-over");
    const file = event.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });

  // Never keep the camera running in a background tab
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && getState().status === "recording") cancel();
  });

  // Choose a method without asking for the camera yet; the user presses the button
  selectMethod("face", { openCameraNow: false });
}

function selectMethod(method, { openCameraNow = true } = {}) {
  const { status } = getState();
  if (status === "recording" || status === "analysing") return;

  releaseCamera();
  setState({ method, status: "idle" });
  $$("[data-method]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.method === method));
  });

  const isUpload = method === "upload";
  dom.stage.hidden = isUpload;
  dom.uploadPanel.hidden = !isUpload;
  dom.title.textContent = TITLES[method];
  dom.guide.className = `guide ${method === "finger" ? "guide-finger" : "guide-face"}`;
  dom.checklist.replaceChildren(...CHECKLISTS[method].map((text) =>
    el("li", {}, el("span", { class: "tick", text: "✓" }), el("span", { text }))
  ));
  setRing(0);
  dom.timer.textContent = String(RECORD_SECONDS);

  if (isUpload) {
    setCameraStatus("hidden");
    setStatus("Choose a 10 to 30 second clip to analyse.");
    render();
  } else if (openCameraNow) {
    openCamera();
  } else {
    setCameraStatus("idle");
    setStatus("Press Turn on camera when you are ready.");
    render();
  }
}

async function openCamera() {
  const { method } = getState();
  if (method === "upload") return;

  if (!navigator.mediaDevices?.getUserMedia) {
    return fail("unsupported", "This browser cannot open the camera. Try Chrome or Edge, or upload a video.");
  }
  if (!window.isSecureContext && !LOCAL_HOSTS.includes(location.hostname)) {
    return fail("insecure", "Open the site at http://localhost:8000 on this computer.");
  }

  releaseCamera();
  setCameraStatus("prompt");
  setStatus("Waiting for camera permission…");

  const facing = method === "finger" ? "environment" : "user";
  let newStream;
  try {
    newStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: facing }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
  } catch (error) {
    return fail(problemFor(error.name));
  }

  // The user may have switched method while the permission prompt was open
  if (getState().method !== method) {
    newStream.getTracks().forEach((track) => track.stop());
    return;
  }

  stream = newStream;
  dom.video.srcObject = stream;
  dom.video.classList.toggle("no-mirror", facing === "environment");
  watchTrack(stream.getVideoTracks()[0]);
  cameraOk = true;
  setState({ status: "ready" });
  setCameraStatus("granted");
  setStatus("Camera ready. Press start when you are settled.");
  render();

  // If no picture arrives within four seconds, the camera is covered or off
  clearTimeout(noVideoTimer);
  noVideoTimer = setTimeout(() => {
    const track = stream?.getVideoTracks()[0];
    if (stream && (!dom.video.videoWidth || track?.muted)) markCameraOff();
  }, 4000);
}

// Map a browser error to one of the permission panel's messages
function problemFor(name) {
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "denied";
    case "NotFoundError":
    case "DevicesNotFoundError":
    case "OverconstrainedError":
      return "notfound";
    case "SecurityError":
      return "insecure";
    default:
      return "busy";
  }
}

function fail(kind, message) {
  cameraOk = false;
  setState({ status: "idle" });
  setCameraStatus(kind);
  setStatus(message ?? "Fix the camera problem above, or upload a video instead.");
  render();
}

// Browsers mute the track when the camera is switched off or covered
function watchTrack(track) {
  if (!track) return;
  track.onmute = markCameraOff;
  track.onended = markCameraOff;
  track.onunmute = markCameraOk;
}

function markCameraOff() {
  cameraOk = false;
  setCameraStatus("off");
  render();
}

function markCameraOk() {
  if (!stream) return;
  cameraOk = true;
  setCameraStatus("granted");
  render();
}

function releaseCamera() {
  clearTimeout(noVideoTimer);
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  cameraOk = false;
  if (dom.video) dom.video.srcObject = null;
}

function startRecording() {
  if (!stream || !cameraOk || getState().status !== "ready") return;

  chunks = [];
  const mimeType = ["video/webm;codecs=vp9", "video/webm", "video/mp4"]
    .find((type) => window.MediaRecorder && MediaRecorder.isTypeSupported(type));
  recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  recorder.ondataavailable = (event) => {
    if (event.data?.size) chunks.push(event.data);
  };
  recorder.onstop = onRecordingStopped;

  recorder.start(250);
  startedAt = performance.now();
  setState({ status: "recording" });
  setStatus("Keep still. You can stop after 10 seconds.");
  render();
  tick();
}

function tick() {
  const elapsed = (performance.now() - startedAt) / 1000;
  dom.timer.textContent = String(Math.max(0, Math.ceil(RECORD_SECONDS - elapsed)));
  setRing(elapsed / RECORD_SECONDS);

  const early = elapsed < MIN_SECONDS;
  dom.stopBtn.disabled = early;
  dom.stopBtn.textContent = early ? `Stop (${Math.ceil(MIN_SECONDS - elapsed)}s)` : "Stop early";

  if (elapsed >= RECORD_SECONDS) {
    stopRecording();
    return;
  }
  frameId = requestAnimationFrame(tick);
}

function stopRecording() {
  cancelAnimationFrame(frameId);
  if (recorder && recorder.state !== "inactive") recorder.stop();
}

function onRecordingStopped() {
  const type = recorder.mimeType || "video/webm";
  const blob = new Blob(chunks, { type });
  const extension = type.includes("mp4") ? "mp4" : "webm";
  releaseCamera();
  analyse(blob, `capture.${extension}`, getState().method);
}

function cancel() {
  cancelAnimationFrame(frameId);
  if (recorder && recorder.state !== "inactive") {
    recorder.onstop = null; // discard the recording
    recorder.stop();
  }
  releaseCamera();
  setState({ status: "idle" });
  setRing(0);
  dom.timer.textContent = String(RECORD_SECONDS);
  setStatus("Stopped. Choose a method to start again.");
  setCameraStatus("idle");
  render();
}

function handleFile(file) {
  const looksLikeVideo = file.type.startsWith("video/") || /\.(mp4|webm|mov|avi|mkv)$/i.test(file.name);
  if (!looksLikeVideo) {
    toast("Please choose a video file.");
    return;
  }
  if (file.size > MAX_BYTES) {
    toast("That file is over 500 MB. Choose a shorter clip.");
    return;
  }
  analyse(file, file.name, dom.uploadType.value);
}

async function analyse(blob, filename, mode) {
  setState({ status: "analysing" });
  setStatus("Analysing your signal…");
  render();

  try {
    const result = await analyseVideo(blob, filename, mode);
    setStatus("Writing your explanation…");
    const insight = await fetchInsightFor(result);
    const record = insight ? { ...result, insight } : result;
    showResult(record, { demo: false });

    const outcome = await saveMeasurement(record, mode);
    let message;
    if (!result.accepted) {
      message = "No heart rate was shown: the signal was too noisy. Keep still for the full 30 seconds in even light.";
    } else if (outcome.saved) {
      message = "Measurement saved to your history.";
    } else if (outcome.reason === "guest") {
      message = "Measurement complete. Log in to save it to your history.";
    } else {
      message = "Measurement complete, but it was not saved. The reason is shown in the history section.";
    }
    toast(message, 7000);

    $("#dashboard").scrollIntoView({ behavior: "smooth" });
    setStatus("Done. Choose a method to measure again.");
  } catch (error) {
    const message = error instanceof ApiError ? error.message : "Something went wrong. Please try again.";
    setStatus(message);
    toast(message, 6000);
  } finally {
    setState({ status: "idle" });
    render();
  }
}

function setRing(fraction) {
  dom.ring.style.strokeDashoffset = `${RING_LENGTH * (1 - Math.min(1, fraction))}`;
}

function setStatus(text) {
  dom.status.textContent = text;
}

// Draw every control from the current state
function render() {
  const { status, method } = getState();
  const busy = status === "recording" || status === "analysing";
  const label = status === "ready" && !cameraOk ? "No video" : STATUS_LABELS[status];

  dom.stage.dataset.state = status;
  dom.chip.textContent = label;
  dom.analysing.hidden = status !== "analysing";

  dom.startBtn.hidden = method === "upload" || busy;
  dom.startBtn.disabled = status !== "ready" || !cameraOk;
  dom.stopBtn.hidden = status !== "recording";
  dom.cancelBtn.hidden = method === "upload" || status === "analysing";
}
