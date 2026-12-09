/*
 * All network calls to the PulseGuard backend live here.
 * The pages never call fetch() directly, so URLs and errors are handled in one place.
 */

const ANALYSE_TIMEOUT_MS = 120_000;
const INSIGHT_TIMEOUT_MS = 20_000;

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request(url, { timeout = 30_000, ...options } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`;
      throw new ApiError(detail, response.status);
    }
    return data;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error.name === "AbortError") {
      throw new ApiError("The analysis took too long. Try a shorter clip.");
    }
    if (error instanceof TypeError) {
      throw new ApiError("The PulseGuard server is not reachable. Start the backend and try again.");
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

// Send a video (or a recorded blob) to the analysis endpoint
export function analyseVideo(blob, filename, mode) {
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("mode", mode);
  return request("/api/analyze", { method: "POST", body: form, timeout: ANALYSE_TIMEOUT_MS });
}

// Ask the backend for the plain-language explanation of a reading
export function fetchInsight(payload) {
  return request("/api/insights", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    timeout: INSIGHT_TIMEOUT_MS,
  });
}
