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

const maxColumns = 100;
const maxRows = 50_000;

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
