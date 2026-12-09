/*
 * Measurement history.
 *  - Signed out: demo rows, clearly labelled, with a button to log in.
 *  - Signed in: the user's own measurements. Each one opens to show the readings,
 *    the saved AI insight and the waveform. A status line explains every save.
 */
import { getState } from "../core/store.js";
import { deleteAllRecords, fetchRecords, insertRecord } from "../core/supabase.js";
import { $, capitalise, el, fmt, formatDate, toast } from "../core/utils.js";
import { drawWave } from "../ui/charts.js";
import { openAuthDialog } from "./auth.js";
import { showDemo, showResult } from "./dashboard.js";

const DAY = 86_400_000;
const MODE_LABEL = { face: "Face", finger: "Fingertip", upload: "Upload" };
const DEMO_ROWS = [
  { created_at: new Date(Date.now() - DAY).toISOString(), mode: "face", bpm: 74, quality_label: "good" },
  { created_at: new Date(Date.now() - 3 * DAY).toISOString(), mode: "finger", bpm: 69, quality_label: "good" },
  { created_at: new Date(Date.now() - 6 * DAY).toISOString(), mode: "face", bpm: 81, quality_label: "fair" },
];

let currentRows = [];

export function initHistory() {
  renderHistory({ loggedIn: false });

  $("#historyList").addEventListener("click", (event) => {
    if (event.target.closest("[data-login]")) {
      openAuthDialog("login", "Log in to see your own measurements, saved to your account.");
      return;
    }
    const openButton = event.target.closest("[data-open-result]");
    if (openButton) {
      const row = currentRows[Number(openButton.dataset.openResult)];
      if (row?.result) {
        showResult(row.result, { demo: false });
        $("#dashboard").scrollIntoView({ behavior: "smooth" });
      }
    }
  });
  $("#clearHistory").addEventListener("click", clearHistory);
  window.addEventListener("pg:auth", (event) => syncWithAccount(event.detail.user));
}

async function syncWithAccount(user) {
  if (!user) {
    currentRows = [];
    renderHistory({ loggedIn: false });
    setStatus("");
    showDemo();
    return;
  }
  const loaded = await refresh();
  if (!loaded) return;
  if (currentRows.length > 0) showResult(currentRows[0].result, { demo: false });
  else showDemo();
}

// Reload the signed-in user's records. Returns false if the list could not be loaded.
async function refresh() {
  try {
    currentRows = await fetchRecords();
    renderHistory({ loggedIn: true, rows: currentRows });
    return true;
  } catch (error) {
    console.error("PulseGuard: could not load history", error);
    currentRows = [];
    renderHistory({ loggedIn: true, error: error.message });
    return false;
  }
}

// Called after every real measurement. Returns what happened, so the scanner can tell the user.
export async function saveMeasurement(result, mode) {
  if (!getState().user) return { saved: false, reason: "guest" };

  setStatus("Saving to your history…");
  try {
    await insertRecord({ mode, result });
  } catch (error) {
    console.error("PulseGuard: save failed", error);
    setStatus(`Not saved: ${error.message}`, "error");
    return { saved: false, reason: "error", message: error.message };
  }

  const loaded = await refresh();
  setStatus(loaded ? "Saved to your history." : "Saved, but the list could not be refreshed. Reload the page.", loaded ? "ok" : "error");
  return { saved: true };
}

async function clearHistory() {
  if (!getState().user) return;
  if (!window.confirm("Delete all your saved measurements? This cannot be undone.")) return;
  try {
    await deleteAllRecords();
    currentRows = [];
    renderHistory({ loggedIn: true, rows: [] });
    setStatus("Your history has been cleared.", "ok");
    showDemo();
    toast("Your history has been cleared.");
  } catch (error) {
    setStatus(error.message, "error");
    toast(error.message, 6000);
  }
}

function setStatus(text, kind = "") {
  const node = $("#historyStatus");
  node.textContent = text;
  node.dataset.kind = kind;
}

function renderHistory({ loggedIn, rows = [], error }) {
  $("#clearHistory").hidden = !loggedIn;
  const items = [];

  if (!loggedIn) {
    items.push(el("div", { class: "notice-card glass" },
      el("p", { text: "You are seeing demo data. Log in to see your own measurements, saved to your account." }),
      el("button", { class: "btn btn-primary btn-sm", type: "button", "data-login": true, text: "Log in" }),
    ));
    items.push(...DEMO_ROWS.map((row) => demoRow(row)));
  } else if (error) {
    items.push(el("div", { class: "empty", text: `Could not load your history: ${error}` }));
  } else if (rows.length === 0) {
    items.push(el("div", { class: "empty", text: "No measurements yet. Your results will be saved here after your next scan." }));
  } else {
    items.push(...rows.map((row, index) => recordItem(row, index)));
  }

  $("#historyList").replaceChildren(...items);
}

function demoRow(row) {
  const quality = row.quality_label ?? "poor";
  return el("div", { class: "history-row glass is-demo" },
    el("span", { class: "fine", text: formatDate(row.created_at) }),
    el("strong", { text: row.bpm != null ? `${row.bpm} BPM` : "No reading" }),
    el("span", { class: "fine", text: "Demo" }),
    el("span", { class: `chip chip-${quality}`, text: capitalise(quality) }),
  );
}

// One saved measurement, which opens to show its details
function recordItem(row, index) {
  const quality = row.quality_label ?? "poor";
  const result = row.result ?? {};
  const insight = result.insight;
  const canvas = el("canvas", { "aria-label": "Pulse waveform for this measurement" });

  const summary = el("summary", {},
    el("span", { class: "fine", text: formatDate(row.created_at) }),
    el("strong", { text: row.bpm != null ? `${row.bpm} BPM` : "No reading" }),
    el("span", { class: "fine", text: MODE_LABEL[row.mode] ?? row.mode }),
    el("span", { class: `chip chip-${quality}`, text: capitalise(quality) }),
  );

  const details = el("details", { class: "history-item glass" },
    summary,
    el("div", { class: "history-detail" },
      el("div", { class: "detail-grid" },
        detailCell("Heart rate", row.bpm != null ? `${row.bpm} BPM` : "—"),
        detailCell("Signal quality", capitalise(quality)),
        detailCell("RMSSD", fmt(result.hrv?.rmssd, 0), result.hrv?.rmssd != null ? "ms" : ""),
        detailCell("Stress", result.stress?.level ? `${capitalise(result.stress.level)}` : "—"),
      ),
      el("div", { class: "detail-chart" }, canvas),
      el("h4", { text: "AI insight" }),
      el("p", { class: "detail-insight", text: insight?.text ?? "No explanation was saved for this measurement." }),
      insight?.tips?.length
        ? el("ul", { class: "detail-tips" }, ...insight.tips.map((tip) => el("li", { text: tip })))
        : null,
      el("button", { class: "btn btn-ghost btn-sm", type: "button", "data-open-result": index, text: "Open on dashboard" }),
    ),
  );

  // Draw the waveform only once the item is open, when the canvas has a size
  details.addEventListener("toggle", () => {
    if (details.open) drawWave(canvas, result.waveform);
  });
  return details;
}

function detailCell(label, value, unit = "") {
  return el("div", { class: "detail-cell" },
    el("span", { text: label }),
    el("strong", { text: unit ? `${value} ${unit}` : value }),
  );
}
