"use strict";

const foreground = document.querySelector("#foreground");
const background = document.querySelector("#background");
const foregroundPicker = document.querySelector("#foreground-picker");
const backgroundPicker = document.querySelector("#background-picker");
const error = document.querySelector("#color-error");
const preview = document.querySelector("#preview");
const results = document.querySelector("#results");
const swap = document.querySelector("#swap");
const thresholds = [
  [document.querySelector("#aa-regular"), 4.5],
  [document.querySelector("#aa-large"), 3],
  [document.querySelector("#aaa-regular"), 7],
  [document.querySelector("#aaa-large"), 4.5],
];

function normalizeHex(value) {
  const hex = value.trim().replace(/^#/, "");
  if (/^[\da-f]{3}$/i.test(hex)) {
    return "#" + [...hex].map((digit) => digit.repeat(2)).join("").toUpperCase();
  }
  return /^[\da-f]{6}$/i.test(hex) ? "#" + hex.toUpperCase() : null;
}

function luminance(hex) {
  const [red, green, blue] = hex.slice(1).match(/../g).map((pair) => {
    const channel = Number.parseInt(pair, 16) / 255;
    return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

function render() {
  const text = normalizeHex(foreground.value);
  const surface = normalizeHex(background.value);
  if (text) foregroundPicker.value = text.toLowerCase();
  if (surface) backgroundPicker.value = surface.toLowerCase();
  foreground.setAttribute("aria-invalid", String(!text));
  background.setAttribute("aria-invalid", String(!surface));

  const valid = Boolean(text && surface);
  error.textContent = valid ? "" : "Enter a 3- or 6-digit hex color, such as #123 or #122233.";
  preview.hidden = !valid;
  results.hidden = !valid;
  swap.disabled = !valid;
  if (!valid) return;

  preview.style.color = text;
  preview.style.backgroundColor = surface;
  const levels = [luminance(text), luminance(surface)];
  const ratio = (Math.max(...levels) + 0.05) / (Math.min(...levels) + 0.05);
  const displayRatio = Number(ratio.toFixed(2));
  const roundsToThreshold = thresholds.some(([, minimum]) => ratio < minimum && displayRatio === minimum);
  document.querySelector("#ratio").textContent = `${roundsToThreshold ? "< " : ""}${displayRatio.toFixed(2)}:1`;
  for (const [output, minimum] of thresholds) {
    output.textContent = ratio >= minimum ? "Pass" : "Fail";
  }
}

for (const [field, picker] of [[foreground, foregroundPicker], [background, backgroundPicker]]) {
  field.addEventListener("input", render);
  field.addEventListener("blur", () => {
    const normalized = normalizeHex(field.value);
    if (normalized) field.value = normalized;
  });
  picker.addEventListener("input", () => {
    field.value = picker.value.toUpperCase();
    render();
  });
}

swap.addEventListener("click", () => {
  [foreground.value, background.value] = [background.value, foreground.value];
  render();
});

render();
