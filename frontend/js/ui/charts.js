/* Static charts for the dashboard: the pulse waveform and the beat-interval bars. */
import { cssVar, sizeCanvas, withAlpha } from "../core/utils.js";

function drawMessage(ctx, w, h, text) {
  ctx.fillStyle = cssVar("--muted", "#888888");
  ctx.font = "500 14px Inter, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(text, w / 2, h / 2);
  ctx.textAlign = "start";
}

export function drawWave(canvas, points) {
  if (!canvas) return;
  const { ctx, w, h } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!Array.isArray(points) || points.length < 2) {
    drawMessage(ctx, w, h, "No waveform yet");
    return;
  }

  const min = Math.min(...points);
  const max = Math.max(...points);
  const span = max - min || 1;
  const accent = cssVar("--accent");
  const pointAt = (i) => [
    (i / (points.length - 1)) * w,
    h * 0.12 + (1 - (points[i] - min) / span) * h * 0.76,
  ];

  ctx.beginPath();
  points.forEach((_, i) => {
    const [x, y] = pointAt(i);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.stroke();

  // Soft fill under the line
  ctx.lineTo(w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  const fill = ctx.createLinearGradient(0, 0, 0, h);
  fill.addColorStop(0, withAlpha(accent, 0.22));
  fill.addColorStop(1, withAlpha(accent, 0));
  ctx.fillStyle = fill;
  ctx.fill();
}

export function drawIbi(canvas, intervals) {
  if (!canvas) return;
  const { ctx, w, h } = sizeCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!Array.isArray(intervals) || intervals.length < 2) {
    drawMessage(ctx, w, h, "No beat intervals yet");
    return;
  }

  const min = Math.min(...intervals);
  const max = Math.max(...intervals);
  const span = Math.max(1, max - min);
  const gap = 3;
  const barWidth = (w - gap * (intervals.length - 1)) / intervals.length;
  const accent = cssVar("--accent");

  intervals.forEach((value, i) => {
    const level = (value - min) / span;
    const barHeight = (0.2 + 0.75 * level) * h;
    ctx.fillStyle = withAlpha(accent, 0.45 + 0.5 * level);
    ctx.fillRect(i * (barWidth + gap), h - barHeight, Math.max(2, barWidth), barHeight);
  });
}
