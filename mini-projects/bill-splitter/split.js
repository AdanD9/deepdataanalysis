"use strict";

const amount = document.querySelector("#amount");
const currency = document.querySelector("#currency");
const tip = document.querySelector("#tip");
const people = document.querySelector("#people");
const presets = document.querySelectorAll("[data-tip]");
const error = document.querySelector("#bill-error");
const results = document.querySelector("#bill-results");

function hundredths(value) {
  const parts = /^(\d{1,7})(?:[.,](\d{0,2}))?$/.exec(value.trim());
  if (!parts) return null;
  return Number(parts[1]) * 100 + Number((parts[2] ?? "").padEnd(2, "0"));
}

function render() {
  const subtotal = hundredths(amount.value);
  const rate = hundredths(tip.value);
  const groupSize = /^\d+$/.test(people.value.trim()) ? Number(people.value) : 0;
  const checks = [
    [amount, subtotal !== null && subtotal <= 100_000_000, "Enter a bill from 0 to 1,000,000 using up to two decimal places."],
    [tip, rate !== null && rate <= 10_000, "Enter a tip from 0% to 100% using up to two decimal places."],
    [people, groupSize >= 1 && groupSize <= 100, "Enter a group size from 1 to 100."],
  ];
  for (const [field, valid] of checks) {
    field.setAttribute("aria-invalid", String(!valid));
  }
  for (const preset of presets) {
    preset.setAttribute("aria-pressed", String(rate === Number(preset.dataset.tip) * 100));
  }
  error.textContent = checks.find(([, valid]) => !valid)?.[2] ?? "";
  results.hidden = Boolean(error.textContent);
  if (results.hidden) return;

  const gratuity = Math.floor((subtotal * rate + 5000) / 10_000);
  const total = subtotal + gratuity;
  const baseShare = Math.floor(total / groupSize);
  const extraShares = total % groupSize;
  const formatting = new Intl.NumberFormat("en", { style: "currency", currency: currency.value });
  const money = (cents) => formatting.format(cents / 100);
  const share = (count, cents) => `${count} ${count === 1 ? "person pays" : "people pay"} ${money(cents)}`;

  document.querySelector("#tip-total").textContent = money(gratuity);
  document.querySelector("#bill-total").textContent = money(total);
  document.querySelector("#allocation").textContent = extraShares
    ? `${share(extraShares, baseShare + 1)} and ${share(groupSize - extraShares, baseShare)}.`
    : `${share(groupSize, baseShare)}${groupSize > 1 ? " each" : ""}.`;
}

for (const field of [amount, currency, tip, people]) {
  field.addEventListener("input", render);
}
for (const preset of presets) {
  preset.addEventListener("click", () => {
    tip.value = preset.dataset.tip;
    render();
  });
}

render();
