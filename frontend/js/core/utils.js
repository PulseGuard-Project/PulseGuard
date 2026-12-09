/* Shared helpers: DOM access, maths, canvas sizing, formatting and toasts. */

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

export const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value));
export const frac = (x) => x - Math.floor(x);
export const capitalise = (text) => (text ? text[0].toUpperCase() + text.slice(1) : "");

export const prefersReducedMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// Read a CSS custom property, for example cssVar("--accent")
export const cssVar = (name, fallback = "#888888") =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

// Convert "#rrggbb" plus an alpha into an rgba() string for canvas drawing
export function withAlpha(hex, alpha) {
  const clean = hex.trim().replace("#", "");
  const full = clean.length === 3 ? clean.split("").map((c) => c + c).join("") : clean;
  const n = parseInt(full, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${clamp(alpha)})`;
}

// Size a canvas for the screen's pixel density. Only resets the bitmap when the size changes.
export function sizeCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const bw = Math.round(w * dpr);
  const bh = Math.round(h * dpr);
  if (canvas.width !== bw || canvas.height !== bh) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// One heartbeat as a value from -1 to 1: P wave, QRS spike, T wave
export function ecgSample(phase) {
  const g = (mu, sigma, amp) => amp * Math.exp(-((phase - mu) ** 2) / (2 * sigma * sigma));
  return g(0.12, 0.025, 0.12) - g(0.28, 0.008, 0.1) + g(0.3, 0.01, 1.0) - g(0.33, 0.01, 0.2) + g(0.55, 0.045, 0.28);
}

// Create an element: el("p", { class: "lead", text: "Hello" }, child1, "text")
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

// Animate a number into a text node. Shows "--" when there is no value.
export function countTo(node, target, duration = 1000) {
  if (!node) return;
  if (target === null || target === undefined || !Number.isFinite(target)) {
    node.textContent = "--";
    return;
  }
  if (prefersReducedMotion()) {
    node.textContent = String(Math.round(target));
    return;
  }
  const start = performance.now();
  const step = (now) => {
    const t = clamp((now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    node.textContent = String(Math.round(target * eased));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// Show a number, or a dash when it is missing
export function fmt(value, digits = 0) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

export function formatDate(timestamp) {
  return new Date(timestamp).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function debounce(fn, wait = 150) {
  let timer = 0;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

let toastTimer = 0;
export function toast(message, duration = 4500) {
  const node = $("#toast");
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    node.hidden = true;
  }, duration);
}
