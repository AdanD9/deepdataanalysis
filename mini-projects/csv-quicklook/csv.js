"use strict";

const sample = `Route,Area,Riders,On time (%)
Green Loop,Central,380,94
Blue Crosstown,West,268,88
"Pier, Market & Main",East,443,96
Museum Connector,Central,175,92
Night Owl,North,82,
Library Shuttle,South,104,98
Hill Express,North,235,89
Union Local,East,291,91
Airport Flyer,West,516,93
Park Circuit,South,143,95
River Crossing,West,327,90
Weekend Express,East,194,
South Local,South,308,85
North Terminal,North,224,87
Central Station,Central,482,97
Market Express,East,371,93`;

const fileInput = document.querySelector("#file");
const query = document.querySelector("#query");
const error = document.querySelector("#csv-error");
const headings = document.querySelector("#headers");
const body = document.querySelector("#rows");
const previous = document.querySelector("#previous");
const next = document.querySelector("#next");
const pageSize = 10;
const maxColumns = 100;
const maxRows = 50_000;
const numberFormat = new Intl.NumberFormat();
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
let data;
let page = 0;
let sort = { column: -1, direction: 1 };
let sorted = [];
let loadVersion = 0;

function parseCsv(text) {
  const records = [];
  let row = [];
  let field = "";
  let quoted = false;
  let quoteClosed = false;

  function endField() {
    row.push(field);
    field = "";
    quoteClosed = false;
    if (row.length > maxColumns) throw new Error(`Use a CSV with at most ${maxColumns} columns.`);
  }

  function endRow() {
    if (!row.length && !field.length && !quoteClosed) return;
    endField();
    records.push(row);
    row = [];
    if (records.length > maxRows + 1) throw new Error("Use a CSV with at most 50,000 data rows.");
  }

  const source = text.replace(/^\uFEFF/, "");
  for (let index = 0; index < source.length; index += 1) {
    const character = source[index];
    if (quoted) {
      if (character !== '"') {
        field += character;
      } else if (source[index + 1] === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = false;
        quoteClosed = true;
      }
    } else if (character === ",") {
      endField();
    } else if (character === "\r" || character === "\n") {
      endRow();
      if (character === "\r" && source[index + 1] === "\n") index += 1;
    } else if (quoteClosed) {
      throw new Error(`Unexpected character after a closing quote in record ${records.length + 1}.`);
    } else if (character === '"') {
      if (field.length) throw new Error(`Unexpected quote in record ${records.length + 1}.`);
      quoted = true;
    } else {
      field += character;
    }
  }
  if (quoted) throw new Error("A quoted cell is missing its closing quote.");
  endRow();
  if (!records.length) throw new Error("The file is empty. Include a header row.");
  return records;
}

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
previous.addEventListener("click", () => {
  page -= 1;
  renderTable();
});
next.addEventListener("click", () => {
  page += 1;
  renderTable();
});

load(sample, "Sample · Transit ridership");
