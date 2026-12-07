"use strict";

const form = document.querySelector("#simulation");
const dice = document.querySelector("#dice");
const trials = document.querySelector("#trials");
const seed = document.querySelector("#seed");
const display = document.querySelector("#distribution");
const percentages = new Intl.NumberFormat(undefined, { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const numberFormat = new Intl.NumberFormat();

function renderDistribution(target, numberOfDice, observed, expected) {
  const peak = Math.max(...(observed ?? []), ...expected);
  const fragment = document.createDocumentFragment();
  for (let sum = numberOfDice; sum <= 6 * numberOfDice; sum += 1) {
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = String(sum);
    row.append(heading);
    for (const [probability, style] of [[observed?.[sum], "simulated"], [expected[sum], "expected"]]) {
      const cell = document.createElement("td");
      row.append(cell);
      if (probability === undefined) {
        cell.textContent = "—";
        continue;
      }
      cell.textContent = percentages.format(probability);
      const bar = document.createElement("span");
      bar.className = `probability-bar ${style}`;
      bar.setAttribute("aria-hidden", "true");
      bar.style.width = `${100 * probability / peak}%`;
      cell.append(bar);
    }
    fragment.append(row);
  }
  target.replaceChildren(fragment);
}

function run() {
  const numberOfDice = Number(dice.value);
  const rolls = Number(trials.value);
  const startingSeed = Number(seed.value);
  const simulation = simulate(numberOfDice, rolls, startingSeed);
  const observed = simulation.counts.map((count) => count / rolls);
  const expected = exactCounts(numberOfDice).map((count) => count / (6 ** numberOfDice));
  const largestDifference = Math.max(...expected.map((probability, sum) => Math.abs(probability - observed[sum])));
  renderDistribution(display, numberOfDice, observed, expected);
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
