/*
 * Scroll reveals, number count-ups, and the cursor spotlight on cards.
 * Every effect turns off when the user prefers reduced motion.
 */
import { $$, countTo, prefersReducedMotion } from "../core/utils.js";

export function initReveal() {
  const items = $$("[data-reveal]");
  if (prefersReducedMotion() || !("IntersectionObserver" in window)) {
    items.forEach((item) => item.classList.add("is-visible"));
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
  );
  items.forEach((item) => observer.observe(item));
}

export function initCounters() {
  const counters = $$("[data-count]");
  if (!("IntersectionObserver" in window)) {
    counters.forEach((node) => countTo(node, Number(node.dataset.count), 1200));
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        countTo(entry.target, Number(entry.target.dataset.count), 1200);
        observer.unobserve(entry.target);
      });
    },
    { threshold: 0.6 }
  );
  counters.forEach((node) => observer.observe(node));
}

// Cards follow the cursor: a soft light spot plus a gentle tilt (fine pointers only)
export function initSpotlight() {
  if (prefersReducedMotion() || !window.matchMedia("(pointer: fine)").matches) return;

  $$(".spot").forEach((card) => {
    card.addEventListener("pointermove", (event) => {
      const rect = card.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      card.style.setProperty("--mx", `${(x * 100).toFixed(1)}%`);
      card.style.setProperty("--my", `${(y * 100).toFixed(1)}%`);
      card.style.setProperty("--rx", `${((0.5 - y) * 4).toFixed(2)}deg`);
      card.style.setProperty("--ry", `${((x - 0.5) * 5).toFixed(2)}deg`);
    });
    card.addEventListener("pointerleave", () => {
      card.style.setProperty("--rx", "0deg");
      card.style.setProperty("--ry", "0deg");
    });
  });
}
