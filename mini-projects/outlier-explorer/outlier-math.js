"use strict";

const sample = "12, 13, 13, 14, 16, 16, 17, 18, 18, 19, 21, 23, 45";

function parseNumbers(text) {
  const tokens = text.trim().split(/[\s,]+/).filter(Boolean);
  if (tokens.length < 4 || tokens.length > 200) throw new Error("Enter between 4 and 200 numbers.");
  const values = tokens.map((token) => {
    const value = Number(token);
    const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(token);
    if (!decimal || !Number.isFinite(value) || Math.abs(value) > 1e9) {
      throw new Error(`“${token.slice(0, 32)}” must be a number between −1 billion and 1 billion.`);
    }
    return value;
  });
  return values.sort((first, second) => first - second);
}

function quantile(values, percentile) {
  const position = (values.length - 1) * percentile;
  const lower = Math.floor(position);
  const fraction = position - lower;
  return values[lower] * (1 - fraction) + values[Math.ceil(position)] * fraction;
}
