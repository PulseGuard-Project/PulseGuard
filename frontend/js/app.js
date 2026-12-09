/*
 * Entry point. Starts each module once the page is ready.
 * Modules own one part of the page each, and share state through core/store.js.
 */
import { CONFIG } from "./core/config.js";
import { initAuth } from "./features/auth.js";
import { initDashboard } from "./features/dashboard.js";
import { initHistory } from "./features/history.js";
import { initScanner } from "./features/scanner.js";
import { initHero } from "./ui/hero.js";
import { initNav } from "./ui/nav.js";
import { initCounters, initReveal, initSpotlight } from "./ui/motion.js";
import { initTheme } from "./ui/theme.js";
import { $ } from "./core/utils.js";

function init() {
  initTheme();
  initNav();
  initReveal();
  initCounters();
  initSpotlight();
  initHero();
  initDashboard();
  initAuth();
  initHistory();
  initScanner();
  fillContactDetails();
  $("#year").textContent = String(new Date().getFullYear());
}

function fillContactDetails() {
  const mailto = `mailto:${CONFIG.contactEmail}`;
  const contact = $("#contactEmail");
  contact.textContent = CONFIG.contactEmail;
  contact.href = mailto;
  $("#reportLink").href = `${mailto}?subject=${encodeURIComponent("PulseGuard feedback")}`;
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
