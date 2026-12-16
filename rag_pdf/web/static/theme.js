// Applies the saved light/dark choice before the page paints (no flash of the other theme).
"use strict";
try {
  const theme = localStorage.getItem("rag-pdf-theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;
} catch (_) { /* storage blocked: follow the system setting */ }
