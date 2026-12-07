"use strict";

const filters = document.querySelector("[data-gallery-filters]");
if (filters) {
  const cards = document.querySelectorAll("[data-project-type]");
  const status = document.querySelector("#filter-status");
  for (const button of filters.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      for (const option of filters.querySelectorAll("button")) {
        option.setAttribute("aria-pressed", String(option === button));
      }
      let visible = 0;
      for (const card of cards) {
        card.hidden = button.value !== "all" && button.value !== card.dataset.projectType;
        if (!card.hidden) visible += 1;
      }
      status.textContent = visible === 1 ? "1 project shown." : visible + " projects shown.";
    });
  }
  filters.hidden = false;
}
