/*
 * Hero animations: the pulse field (rings from a core) and the ECG strip.
 * Both beat at the current rate from the shared store and pause when off screen.
 */
import { getState } from "../core/store.js";
import { cssVar, ecgSample, frac, prefersReducedMotion, sizeCanvas, withAlpha } from "../core/utils.js";

// Fixed "random" scatter using the golden angle, so the layout is stable on every load
const DOTS = Array.from({ length: 64 }, (_, i) => ({
  angle: (i * 2.399963) % (Math.PI * 2),
  radius: 0.3 + ((i * 0.618034) % 1) * 0.65,
  size: 0.8 + ((i * 0.37) % 1) * 1.6,
  drift: 0.02 + ((i * 0.13) % 1) * 0.04,
}));

export function initHero() {
  const field = document.getElementById("pulseField");
  const strip = document.getElementById("heroEcg");
  if (field) animate(field, drawPulseField);
  if (strip) animate(strip, drawEcgStrip);
}

function animate(canvas, draw) {
  const start = performance.now();
  let visible = true;

  if ("IntersectionObserver" in window) {
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
    }).observe(canvas);
  }

  const frame = (now) => {
    if (visible) {
      const { ctx, w, h } = sizeCanvas(canvas);
      draw(ctx, w, h, (now - start) / 1000);
    }
    requestAnimationFrame(frame);
  };

  // Reduced motion: draw one still frame and stop
  if (prefersReducedMotion()) {
    const { ctx, w, h } = sizeCanvas(canvas);
    draw(ctx, w, h, 0);
    return;
  }
  requestAnimationFrame(frame);
}

function drawPulseField(ctx, w, h, t) {
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;
  const R = Math.min(w, h) / 2;
  const accent = cssVar("--accent", "#e0764a");
  const moss = cssVar("--moss", "#9cc3a8");
  const phase = frac((t * getState().bpm) / 60);

  // Faint drifting particles
  for (const dot of DOTS) {
    const a = dot.angle + t * dot.drift;
    const x = cx + Math.cos(a) * dot.radius * R;
    const y = cy + Math.sin(a) * dot.radius * R;
    ctx.fillStyle = withAlpha(moss, 0.3 + 0.2 * Math.sin(t * 1.3 + dot.angle));
    ctx.beginPath();
    ctx.arc(x, y, dot.size, 0, Math.PI * 2);
    ctx.fill();
  }

  // Three rings leave the core on every beat and fade as they grow
  for (let i = 0; i < 3; i++) {
    const p = frac(phase + i / 3);
    ctx.strokeStyle = withAlpha(accent, (1 - p) * 0.5);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (0.2 + 0.72 * p), 0, Math.PI * 2);
    ctx.stroke();
  }

  // The core: a sharp swell on each beat, then a soft glow
  const beat = Math.exp(-phase * 7);
  const core = R * (0.17 + 0.03 * beat);
  const glow = ctx.createRadialGradient(cx, cy, core * 0.5, cx, cy, core * 2.6);
  glow.addColorStop(0, withAlpha(accent, 0.45 + 0.25 * beat));
  glow.addColorStop(1, withAlpha(accent, 0));
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(cx, cy, core * 2.6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = accent;
  ctx.beginPath();
  ctx.arc(cx, cy, core, 0, Math.PI * 2);
  ctx.fill();
}

function drawEcgStrip(ctx, w, h, t) {
  ctx.clearRect(0, 0, w, h);
  const bpm = getState().bpm;
  const beatsOnScreen = 3.2;
  const baseline = h * 0.55;
  const amplitude = h * 0.38;

  ctx.beginPath();
  for (let x = 0; x <= w; x += 2) {
    const phase = frac((x / w) * beatsOnScreen - (t * bpm) / 60);
    const y = baseline - ecgSample(phase) * amplitude;
    if (x === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = cssVar("--accent", "#e0764a");
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.stroke();
}
