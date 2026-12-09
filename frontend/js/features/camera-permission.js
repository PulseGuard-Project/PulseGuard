/*
 * Camera permission panel. It says what the browser is asking, shows the current
 * state, and gives the next step in plain words, so a blocked camera never looks
 * like a broken page.
 */
import { $, el } from "../core/utils.js";

const MESSAGES = {
  insecure: {
    title: "Camera blocked on this address",
    text: "Browsers only allow camera access on localhost or HTTPS. Open the site at http://localhost:8000 on this computer.",
    primary: null,
  },
  unsupported: {
    title: "This browser cannot open the camera",
    text: "Use the latest Chrome or Edge, or upload a video instead.",
    primary: null,
  },
  idle: {
    title: "Turn on your camera",
    text: "Press the button. Your browser will ask you to allow the camera. The video is sent to PulseGuard only when you finish a scan, and it is deleted after analysis.",
    primary: "Turn on camera",
  },
  prompt: {
    title: "Allow camera access",
    text: "Your browser will ask for permission. Choose Allow, so PulseGuard can see your face or fingertip.",
    primary: "Allow camera",
  },
  denied: {
    title: "Camera access is blocked",
    text: "The browser or Windows is blocking the camera for this site. Follow these steps, then press the button below.",
    steps: [
      "Click the camera icon (or the padlock) at the right of the address bar.",
      "Set Camera to Allow, then close the menu.",
      "If there is no icon, open Windows Settings, then Privacy & security, then Camera. Turn on Camera access and Let desktop apps access your camera.",
      "Close and reopen the browser, then press the button below.",
    ],
    primary: "I've allowed it, try again",
  },
  notfound: {
    title: "No camera found",
    text: "Connect a webcam, or check that the camera is enabled in Windows (Device Manager, then Cameras). You can also upload a video.",
    primary: "Try again",
  },
  busy: {
    title: "The camera is in use",
    text: "Another app (for example Zoom, Teams, or another browser tab) is using the camera. Close it, then try again.",
    primary: "Try again",
  },
  off: {
    title: "The camera is on, but no video is coming through",
    text: "The camera may be covered, switched off, or disabled by a privacy shutter or a keyboard key. Check it, then try again.",
    primary: "Try again",
  },
};

const PILL_LABELS = {
  idle: "Camera not started",
  prompt: "Waiting for permission",
  granted: "Camera ready",
  off: "No video",
  denied: "Camera blocked",
  notfound: "No camera",
  busy: "Camera in use",
  insecure: "Camera blocked",
  unsupported: "Camera unavailable",
};

let handlers = { onRequest: () => {}, onUpload: () => {} };
let currentKind = "idle";

export function initCameraPermission(callbacks) {
  handlers = callbacks;
  $("#permPrimary").addEventListener("click", () => handlers.onRequest());
  $("#permUpload").addEventListener("click", () => handlers.onUpload());
  setCameraStatus("idle");
  watchBrowserPermission();
}

// kind: "hidden" | "idle" | "prompt" | "granted" | "off" | "denied" | "notfound" | "busy" | "insecure" | "unsupported"
export function setCameraStatus(kind) {
  currentKind = kind;
  const pill = $("#cameraStatus");
  pill.hidden = kind === "hidden";
  pill.textContent = PILL_LABELS[kind] ?? "";
  pill.dataset.kind = kind;

  const info = MESSAGES[kind];
  const card = $("#permCard");
  card.hidden = !info;
  if (!info) return;

  card.dataset.kind = kind;
  $("#permTitle").textContent = info.title;
  $("#permText").textContent = info.text;

  const steps = $("#permSteps");
  steps.hidden = !info.steps;
  steps.replaceChildren(...(info.steps ?? []).map((step) => el("li", { text: step })));

  const primary = $("#permPrimary");
  primary.hidden = !info.primary;
  primary.textContent = info.primary ?? "";
}

// Show a blocked permission before the user presses start, and clear it if they fix it
async function watchBrowserPermission() {
  if (!navigator.permissions?.query) return;
  try {
    const status = await navigator.permissions.query({ name: "camera" });
    const apply = () => {
      if (currentKind !== "idle" && currentKind !== "denied") return; // never interrupt a scan
      if (status.state === "denied") setCameraStatus("denied");
      else if (currentKind === "denied") setCameraStatus("idle");
    };
    apply();
    status.onchange = apply;
  } catch {
    /* some browsers do not let pages query the camera permission */
  }
}
