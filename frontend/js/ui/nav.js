/*
 * Header behaviour: glass background after scrolling, the mobile menu,
 * and highlighting the link for the section currently on screen.
 */
import { $, $$ } from "../core/utils.js";

export function initNav() {
  const header = $("#siteHeader");
  const menuButton = $("#menuBtn");
  const nav = $("#primaryNav");

  const onScroll = () => header.classList.toggle("is-scrolled", window.scrollY > 12);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const setMenu = (open) => {
    header.classList.toggle("menu-open", open);
    menuButton.setAttribute("aria-expanded", String(open));
    menuButton.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  };

  menuButton.addEventListener("click", () => {
    setMenu(!header.classList.contains("menu-open"));
  });

  // One listener on the nav handles every link (event delegation)
  nav.addEventListener("click", (event) => {
    if (event.target.closest("a")) setMenu(false);
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setMenu(false);
  });

  // Highlight the nav link whose section is in the middle of the screen
  const links = $$("#primaryNav a");
  const sections = links
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries
          .filter((entry) => entry.isIntersecting)
          .forEach((entry) => {
            links.forEach((link) =>
              link.classList.toggle("is-active", link.getAttribute("href") === `#${entry.target.id}`)
            );
          });
      },
      { rootMargin: "-45% 0px -50% 0px" }
    );
    sections.forEach((section) => observer.observe(section));
  }
}
