"use strict";

const form = document.querySelector("#simulation");
const dice = document.querySelector("#dice");
const trials = document.querySelector("#trials");
const seed = document.querySelector("#seed");
const display = document.querySelector("#distribution");
const percentages = new Intl.NumberFormat(undefined, { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const numberFormat = new Intl.NumberFormat();

function run() {
  const numberOfDice = Number(dice.value);
  const rolls = Number(trials.value);
  const startingSeed = Number(seed.value);
  const combinations = exactCounts(numberOfDice);
  const simulation = simulate(numberOfDice, rolls, startingSeed);
  const totalOutcomes = 6 ** numberOfDice;
  const observed = simulation.counts.map((count) => count / rolls);
  const expected = combinations.map((count) => count / totalOutcomes);
  const peak = Math.max(...observed, ...expected);
  let largestDifference = 0;

  const fragment = document.createDocumentFragment();
  for (let sum = numberOfDice; sum <= 6 * numberOfDice; sum += 1) {
    largestDifference = Math.max(largestDifference, Math.abs(observed[sum] - expected[sum]));
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = String(sum);
    row.append(heading);
    for (const [probability, style] of [[observed[sum], "simulated"], [expected[sum], "expected"]]) {
      const cell = document.createElement("td");
      cell.textContent = percentages.format(probability);
      const bar = document.createElement("span");
      bar.className = `probability-bar ${style}`;
      bar.setAttribute("aria-hidden", "true");
      bar.style.width = `${100 * probability / peak}%`;
      cell.append(bar);
      row.append(cell);
    }
    fragment.append(row);
  }
  display.replaceChildren(fragment);
  document.querySelector("#run-summary").textContent =
    `${numberFormat.format(rolls)} rolls with ${numberOfDice} ${numberOfDice === 1 ? "die" : "dice"} · Seed ${startingSeed}`;
  document.querySelector("#observed-mean").textContent = simulation.mean.toFixed(2);
  document.querySelector("#exact-mean").textContent = (3.5 * numberOfDice).toFixed(2);
  document.querySelector("#max-error").textContent = `${(100 * largestDifference).toFixed(2)} pp`;
  document.querySelector("#max-error").title = "Percentage points";
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  run();
});
document.querySelector("#new-seed").addEventListener("click", () => {
  const [value] = crypto.getRandomValues(new Uint32Array(1));
  seed.value = value;
  form.requestSubmit();
});
run();
