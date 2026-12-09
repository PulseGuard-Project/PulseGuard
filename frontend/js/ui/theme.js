/*
 * Light and dark mode.
 * The choice is saved in localStorage. Until the user picks one, the page follows the system setting.
 */
import { $, prefersReducedMotion } from "../core/utils.js";

const STORAGE_KEY = "pg-theme";
const listeners = new Set();

export const currentTheme = () =>
  document.documentElement.dataset.theme === "light" ? "light" : "dark";

// Other modules (for example the charts) subscribe to redraw in the new colours
export function onThemeChange(callback) {
  listeners.add(callback);
  return () => listeners.delete(callback);
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const toggle = $("#themeToggle");
  const isLight = theme === "light";
  toggle.setAttribute("aria-label", isLight ? "Switch to dark mode" : "Switch to light mode");
  toggle.setAttribute("aria-pressed", String(isLight));
  listeners.forEach((callback) => callback(theme));
}

export function setTheme(theme) {
  try {
    localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    /* storage can be blocked; the theme still changes for this visit */
  }
  // Animate the switch with the View Transitions API where it is supported
  if (document.startViewTransition && !prefersReducedMotion()) {
    document.startViewTransition(() => applyTheme(theme));
  } else {
    applyTheme(theme);
  }
}

export function initTheme() {
  $("#themeToggle").addEventListener("click", () => {
    setTheme(currentTheme() === "light" ? "dark" : "light");
  });

  applyTheme(currentTheme());

  // Follow the system setting only while the user has not chosen a theme
  window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", (event) => {
    let saved = null;
    try {
      saved = localStorage.getItem(STORAGE_KEY);
    } catch {
      /* ignore */
    }
    if (!saved) applyTheme(event.matches ? "light" : "dark");
  });
}
