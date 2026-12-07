"use strict";

const fileInput = document.querySelector("#file");
const query = document.querySelector("#query");
const error = document.querySelector("#csv-error");
const headings = document.querySelector("#headers");
const body = document.querySelector("#rows");
const previous = document.querySelector("#previous");
const next = document.querySelector("#next");
const profileColumn = document.querySelector("#profile-column");
const numericProfile = document.querySelector("#numeric-profile");
const pageSize = 10;
const numberFormat = new Intl.NumberFormat();
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
let data;
let page = 0;
let sort = { column: -1, direction: 1 };
let sorted = [];
let loadVersion = 0;

function prepare(text) {
  const [headerRow, ...rows] = parseCsv(text);
  const headers = headerRow.map((value, index) => value.trim() || `Column ${index + 1}`);
  const numeric = headers.map(() => true);
  let missing = 0;
  const searchText = rows.map((row, index) => {
    if (row.length > headers.length) {
      throw new Error(`Record ${index + 2} contains more values than the header.`);
    }
    for (let column = 0; column < headers.length; column += 1) {
      const value = row[column]?.trim();
      if (!value) {
        missing += 1;
      } else if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value) || !Number.isFinite(Number(value))) {
        numeric[column] = false;
      }
    }
    return row.join("\u0000").toLocaleLowerCase();
  });
  return { headers, rows, numeric, searchText, missing };
}

function updateSort() {
  const { column, direction } = sort;
  sorted = data.rows.map((_, index) => index);
  if (column < 0) return;
  const numeric = data.numeric[column];
  sorted.sort((left, right) => {
    const first = data.rows[left][column]?.trim() ?? "";
    const second = data.rows[right][column]?.trim() ?? "";
    if (!first || !second) return Number(!first) - Number(!second);
    const result = numeric ? Number(first) - Number(second) : collator.compare(first, second);
    return direction * result;
  });
}

function renderProfile() {
  const column = Number(profileColumn.value);
  const values = data.rows.map((row) => row[column]?.trim()).filter(Boolean);
  const blank = data.rows.length - values.length;
  document.querySelector("#profile-completeness").textContent =
    `${numberFormat.format(values.length)} filled · ${numberFormat.format(blank)} blank`;
  const meter = document.querySelector("#profile-meter");
  meter.hidden = data.rows.length === 0;
  meter.value = data.rows.length ? values.length / data.rows.length : 0;
  numericProfile.hidden = !data.numeric[column] || !values.length;
  document.querySelector("#profile-distinct").textContent = !values.length || !numericProfile.hidden
    ? "" : `${numberFormat.format(new Set(values).size)} distinct nonblank values`;
  if (numericProfile.hidden) return;

  const numbers = values.map(Number).sort((a, b) => a - b);
  const middle = Math.floor(numbers.length / 2);
  const median = numbers.length % 2 ? numbers[middle] : numbers[middle - 1] / 2 + numbers[middle] / 2;
  for (const [id, value] of [["min", numbers[0]], ["median", median], ["max", numbers.at(-1)]]) {
    document.querySelector(`#profile-${id}`).textContent = numberFormat.format(value);
  }
}

function renderTable() {
  const term = query.value.trim().toLocaleLowerCase();
  const matches = term ? sorted.filter((index) => data.searchText[index].includes(term)) : sorted;
  const start = page * pageSize;
  const end = Math.min(start + pageSize, matches.length);
  const fragment = document.createDocumentFragment();
  for (const index of matches.slice(start, end)) {
    const row = document.createElement("tr");
    data.headers.forEach((_, column) => {
      const cell = document.createElement("td");
      const value = data.rows[index][column];
      cell.textContent = value?.trim() ? value : "—";
      row.append(cell);
    });
    fragment.append(row);
  }
  if (!matches.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = data.headers.length;
    cell.textContent = term ? "No rows match the search." : "The file contains only a header row.";
    row.append(cell);
    fragment.append(row);
  }
  body.replaceChildren(fragment);
  document.querySelector("#range").textContent = matches.length
    ? `${numberFormat.format(start + 1)}–${numberFormat.format(end)} of ${numberFormat.format(matches.length)} rows`
    : "0 rows";
  previous.disabled = page === 0;
  next.disabled = end === matches.length;
}

function load(text, name) {
  data = prepare(text);
  sort = { column: -1, direction: 1 };
  page = 0;
  query.value = "";
  headings.replaceChildren();
  data.headers.forEach((label, column) => {
    const heading = document.createElement("th");
    heading.scope = "col";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sort-button";
    const arrow = document.createElement("span");
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "↕";
    button.append(label, arrow);
    button.addEventListener("click", () => {
      const direction = sort.column === column ? -sort.direction : 1;
      const oldHeading = headings.cells[sort.column];
      if (oldHeading) {
        oldHeading.removeAttribute("aria-sort");
        oldHeading.querySelector("span").textContent = "↕";
      }
      sort = { column, direction };
      heading.setAttribute("aria-sort", direction === 1 ? "ascending" : "descending");
      arrow.textContent = direction === 1 ? "↑" : "↓";
      page = 0;
      updateSort();
      renderTable();
    });
    heading.append(button);
    headings.append(heading);
  });
  document.querySelector("#source").textContent = name;
  document.querySelector("#row-count").textContent = numberFormat.format(data.rows.length);
  document.querySelector("#column-count").textContent = numberFormat.format(data.headers.length);
  document.querySelector("#missing-count").textContent = numberFormat.format(data.missing);
  error.textContent = "";
  const profileOptions = document.createDocumentFragment();
  data.headers.forEach((label, column) => profileOptions.append(new Option(label, column)));
  profileColumn.replaceChildren(profileOptions);
  renderProfile();
  updateSort();
  renderTable();
}

fileInput.addEventListener("change", async () => {
  const [file] = fileInput.files;
  if (!file) return;
  const version = ++loadVersion;
  fileInput.value = "";
  try {
    if (file.size > 2_000_000) throw new Error("Choose a CSV file no larger than 2 MB.");
    const text = await file.text();
    if (version === loadVersion) load(text, file.name);
  } catch (cause) {
    if (version === loadVersion) error.textContent = `Could not open ${file.name}. ${cause.message}`;
  }
});

document.querySelector("#sample").addEventListener("click", () => {
  loadVersion += 1;
  load(sample, "Sample · Transit ridership");
});
query.addEventListener("input", () => {
  page = 0;
  renderTable();
});
profileColumn.addEventListener("change", renderProfile);
previous.addEventListener("click", () => {
  page -= 1;
  renderTable();
});
next.addEventListener("click", () => {
  page += 1;
  renderTable();
});

load(sample, "Sample · Transit ridership");
