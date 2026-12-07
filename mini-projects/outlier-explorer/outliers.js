"use strict";

const input = document.querySelector("#values");
const form = document.querySelector("#analysis");
const results = document.querySelector("#analysis-results");
const error = document.querySelector("#values-error");
const plot = document.querySelector("#plot");
const numberFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 12 });
const show = (value) => numberFormat.format(value);

function drawPlot(minimum, maximum, q1, median, q3, lowWhisker, highWhisker, outliers) {
  const position = (value) => minimum === maximum ? 50 : 100 * (value - minimum) / (maximum - minimum);
  function mark(className, start, end = start) {
    const element = document.createElement("span");
    element.className = className;
    element.style.setProperty("--left", `${position(start)}%`);
    element.style.setProperty("--width", `${position(end) - position(start)}%`);
    return element;
  }
  plot.replaceChildren(
    mark("whisker", lowWhisker, highWhisker),
    mark("box", q1, q3),
    mark("median", median),
    ...[...new Set(outliers)].map((value) => mark("plot-dot", value)),
  );
}

function analyze() {
  let values;
  try {
    values = parseNumbers(input.value);
  } catch (cause) {
    input.setAttribute("aria-invalid", "true");
    results.hidden = true;
    error.textContent = cause.message;
    return;
  }
  input.removeAttribute("aria-invalid");
  error.textContent = "";
  const minimum = values[0];
  const maximum = values.at(-1);
  const q1 = quantile(values, 0.25);
  const median = quantile(values, 0.5);
  const q3 = quantile(values, 0.75);
  const iqr = q3 - q1;
  const lowerFence = q1 - 1.5 * iqr;
  const upperFence = q3 + 1.5 * iqr;
  const lowWhisker = Math.min(q1, values.find((value) => value >= lowerFence));
  const highWhisker = Math.max(q3, values.findLast((value) => value <= upperFence));
  const outliers = values.filter((value) => value < lowerFence || value > upperFence);
  drawPlot(minimum, maximum, q1, median, q3, lowWhisker, highWhisker, outliers);
  for (const [id, value] of Object.entries({ q1, median, q3, iqr })) {
    document.getElementById(id).textContent = show(value);
  }
  document.querySelector("#minimum").textContent = `Min ${show(minimum)}`;
  document.querySelector("#maximum").textContent = `Max ${show(maximum)}`;
  document.querySelector("#whisker-range").textContent = `Whiskers span ${show(lowWhisker)} to ${show(highWhisker)}.`;
  document.querySelector("#outlier-count").textContent =
    `${outliers.length} potential ${outliers.length === 1 ? "outlier" : "outliers"}`;
  const outlierValues = document.querySelector("#outlier-values");
  outlierValues.hidden = outliers.length === 0;
  outlierValues.textContent = outliers.map(show).join(", ");
  document.querySelector("#fences").textContent =
    `Fences run from ${show(lowerFence)} to ${show(upperFence)}. Quartiles use linear interpolation.`;
  const inside = values.filter((value) => value >= lowerFence && value <= upperFence);
  for (const [subset, numbers] of [["all", values], ["inside", inside]]) {
    document.querySelector(`#${subset}-count`).textContent = numbers.length;
    document.querySelector(`#${subset}-mean`).textContent =
      show(numbers.reduce((sum, value) => sum + value / numbers.length, 0));
    document.querySelector(`#${subset}-median`).textContent = show(quantile(numbers, 0.5));
  }
  results.hidden = false;
}

function loadSample() {
  input.value = sample;
  analyze();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  analyze();
});
document.querySelector("#sample").addEventListener("click", loadSample);
loadSample();
