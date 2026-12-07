"use strict";

(() => {
  const page = document.body.dataset.study;
  const view = document.querySelector("#view");
  const setting = document.querySelector("#setting");
  const settingValue = document.querySelector("#setting-value");
  const extraSetting = document.querySelector("#extra-setting");
  const extraSettingValue = document.querySelector("#extra-setting-value");
  const canvas = document.querySelector("#plot");
  const legend = document.querySelector("#plot-legend");
  const result = document.querySelector("#plot-result");
  const table = document.querySelector("#plot-table table");
  const chartSource = document.querySelector("#case-charts");
  const caseCharts = chartSource ? JSON.parse(chartSource.textContent) : null;
  const colors = ["#255786", "#ab4b31", "#187568", "#6e547e"];
  const numbers = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
  const rollsPerStep = [25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000];
  let current;

  function format(value, unit = "") {
    if (value === null) return "—";
    if (unit === "$") return `$${numbers.format(value)}`;
    return numbers.format(value) + unit;
  }

  function breast(cutoff) {
    const rates = researchPlotData.breast.rates;
    const [tn, fp, fn, tp] = rates[cutoff];
    return {
      x: rates.map((_, index) => `${index}%`), xLabel: "Score threshold", yLabel: "Rate (%)",
      kind: "line", unit: "%", bounds: [0, 100], focus: cutoff, setting: (cutoff / 100).toFixed(2),
      series: [
        { name: "Malignant recall", values: rates.map((row) => row[3] / (row[2] + row[3]) * 100) },
        { name: "Benign specificity", values: rates.map((row) => row[0] / (row[0] + row[1]) * 100) },
      ],
      summary: `At ${(cutoff / 100).toFixed(2)}, the model flags ${tp} of ${tp + fn} malignant cases and ${fp} of ${tn + fp} benign cases.`,
    };
  }

  function bank(model, budget) {
    const data = researchPlotData.bank;
    const captured = data.captured[model];
    const chosen = data.selected[budget];
    const found = captured[budget];
    const percent = captured.map((count) => 100 * count / data.subscribers);
    return {
      x: captured.map((_, index) => `${index}%`), xLabel: "Share of records selected", yLabel: "Subscribers captured (%)",
      kind: "line", unit: "%", bounds: [0, 100], focus: budget, setting: `${budget}%`,
      series: [
        { name: view.selectedOptions[0].textContent, values: percent },
        { name: "Random ranking", values: captured.map((_, index) => index), style: "reference" },
      ],
      summary: `${format(chosen)} selected · ${format(found)} of ${format(data.subscribers)} subscribers captured · ${format(100 * found / chosen, "%")} precision.`,
    };
  }

  function histogram(column, binCount) {
    const [, ...rows] = parseCsv(sample);
    const values = rows.map((row) => row[column]?.trim()).filter(Boolean).map(Number).filter(Number.isFinite);
    const minimum = Math.min(...values);
    const maximum = Math.max(...values);
    const width = (maximum - minimum) / binCount;
    const counts = Array(binCount).fill(0);
    for (const value of values) {
      counts[Math.min(binCount - 1, Math.floor((value - minimum) / width))] += 1;
    }
    return {
      x: counts.map((_, index) => `${format(minimum + index * width)}–${format(minimum + (index + 1) * width)}`),
      xLabel: view.selectedOptions[0].textContent, yLabel: "Rows in bin", kind: "bars", setting: binCount,
      series: [{ name: "Sample rows", values: counts }],
      summary: `${values.length} numeric values across ${binCount} bins · ${rows.length - values.length} blank or nonnumeric cells.`,
    };
  }

  function dice(count, step) {
    const rolls = rollsPerStep[step];
    const exact = exactCounts(count).slice(count).map((value) => 100 * value / (6 ** count));
    const model = simulate(count, rolls, 2026);
    const observed = model.counts.slice(count).map((value) => 100 * value / rolls);
    const deviation = Math.max(...observed.map((value, index) => Math.abs(value - exact[index])));
    return {
      x: exact.map((_, index) => count + index), xLabel: "Sum of the dice", yLabel: "Share of rolls (%)",
      kind: "bars", unit: "%", setting: format(rolls),
      series: [{ name: "Simulated", values: observed }, { name: "Exact", values: exact }],
      summary: `${format(rolls)} simulated rolls · mean ${format(model.mean)} · largest gap from exact ${format(deviation)} percentage points.`,
    };
  }

  function outliers(dataset, multiplier) {
    const values = dataset === "delivery" ? parseNumbers(sample) : [-18, -3, 2, 4, 4, 5, 5, 5, 6, 6, 8, 12, 24];
    const q1 = quantile(values, 0.25);
    const q3 = quantile(values, 0.75);
    const spread = (q3 - q1) * multiplier;
    const lower = q1 - spread;
    const upper = q3 + spread;
    const outside = (value) => value < lower || value > upper;
    const flagged = values.filter(outside);
    return {
      x: values.map((_, index) => index + 1), xLabel: "Position after sorting", yLabel: "Observed value",
      kind: "dots", setting: `${multiplier.toFixed(1)}×`,
      series: [
        { name: "Inside fences", values: values.map((value) => outside(value) ? null : value) },
        { name: "Flagged", values: values.map((value) => outside(value) ? value : null) },
        { name: "Lower fence", values: values.map(() => lower), style: "reference" },
        { name: "Upper fence", values: values.map(() => upper), style: "reference" },
      ],
      summary: `Fences run from ${format(lower)} to ${format(upper)}. ${flagged.length ? `Flagged values: ${flagged.map((value) => format(value)).join(", ")}.` : "All values are inside."}`,
    };
  }

  const probabilityGrid = Array.from({ length: 101 }, (_, index) => index / 100);
  const probabilityLabels = probabilityGrid.map((_, index) => `${index}%`);

  function combinations(n, k) {
    let value = 1;
    for (let i = 1; i <= k; i += 1) value *= (n - i + 1) / i;
    return value;
  }

  function betaDensity(a, b) {
    const scale = (a + b - 1) * combinations(a + b - 2, a - 1);
    return probabilityGrid.map((p) => scale * p ** (a - 1) * (1 - p) ** (b - 1));
  }

  function betaQuantile(a, b, mass) {
    const n = a + b - 1;
    const terms = Array.from({ length: n - a + 1 }, (_, index) => combinations(n, index + a));
    let low = 0;
    let high = 1;
    for (let iteration = 0; iteration < 40; iteration += 1) {
      const p = (low + high) / 2;
      const cdf = terms.reduce((total, coefficient, index) => {
        const successes = a + index;
        return total + coefficient * p ** successes * (1 - p) ** (n - successes);
      }, 0);
      if (cdf < mass) low = p;
      else high = p;
    }
    return (low + high) / 2;
  }

  function bayesian(prior, trials) {
    const priors = { uniform: [1, 1], high: [6, 2], low: [2, 6], centered: [10, 10] };
    const successes = Math.min(Number(extraSetting.value), trials);
    extraSetting.max = trials;
    extraSetting.value = successes;
    const [a, b] = priors[prior];
    const posteriorA = a + successes;
    const posteriorB = b + trials - successes;
    const percent = (value) => `${(100 * value).toFixed(1)}%`;
    const mean = percent(posteriorA / (posteriorA + posteriorB));
    const low = percent(betaQuantile(posteriorA, posteriorB, 0.025));
    const high = percent(betaQuantile(posteriorA, posteriorB, 0.975));
    return {
      x: probabilityLabels, xLabel: "Success probability", yLabel: "Probability density", kind: "line",
      setting: trials, extraSetting: successes,
      series: [{ name: "Prior", values: betaDensity(a, b), style: "reference" },
        { name: "Posterior", values: betaDensity(posteriorA, posteriorB) }],
      summary: `Posterior mean ${mean}. The middle 95% of posterior probability is between ${low} and ${high}.`,
    };
  }

  function threshold(prevalence, cutoff) {
    const recall = probabilityGrid.map((t) => 1 - t ** 3);
    const falsePositive = probabilityGrid.map((t) => (1 - t) ** 3);
    const precision = recall.map((rate, index) => {
      const tp = prevalence * rate;
      const fp = (1 - prevalence) * falsePositive[index];
      return tp + fp > 0 ? 100 * tp / (tp + fp) : null;
    });
    const trueAlerts = 1000 * prevalence * recall[cutoff];
    const falseAlerts = 1000 * (1 - prevalence) * falsePositive[cutoff];
    return {
      x: probabilityLabels, xLabel: "Score cutoff", yLabel: "Rate (%)", kind: "line",
      unit: "%", bounds: [0, 100], focus: cutoff, setting: probabilityLabels[cutoff],
      series: [
        { name: "Recall", values: recall.map((rate) => 100 * rate) },
        { name: "Specificity", values: falsePositive.map((rate) => 100 * (1 - rate)) },
        { name: "Precision", values: precision },
      ],
      summary: `Per 1,000 cases, about ${Math.round(trueAlerts)} true alerts and ${Math.round(falseAlerts)} false alerts. Precision ${precision[cutoff].toFixed(1)}%.`,
    };
  }

  function model() {
    const choice = view?.value;
    const value = Number(setting?.value);
    if (caseCharts) return caseCharts[choice ?? "0"];
    switch (page) {
      case "breast": return breast(value);
      case "bank": return bank(choice, value);
      case "csv": return histogram(Number(choice), value);
      case "dice": return dice(Number(choice), value);
      case "outlier": return outliers(choice, value);
      case "bayes-update": return bayesian(choice, value);
      case "threshold-lab": return threshold(Number(choice) / 100, value);
      default: return researchPlotData[page][choice];
    }
  }

  function verticalScale(chart) {
    if (chart.bounds) {
      const [low, high] = chart.bounds;
      return { low, high, gap: (high - low) / 5 };
    }
    const values = chart.series.flatMap((series) => series.values).filter(Number.isFinite);
    const minimum = Math.min(0, ...values);
    const maximum = Math.max(0, ...values);
    const rough = (maximum - minimum) / 5 || 1;
    const magnitude = 10 ** Math.floor(Math.log10(rough));
    const gap = [1, 2, 2.5, 5, 10].find((factor) => factor * magnitude >= rough) * magnitude;
    const low = Math.floor(minimum / gap) * gap;
    const high = Math.max(low + gap, Math.ceil(maximum / gap) * gap);
    return { low, high, gap };
  }

  function draw(chart) {
    const context = canvas.getContext("2d");
    if (!context) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 100 || height < 100) return;
    const density = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    context.scale(density, density);
    const left = 49;
    const top = 29;
    const right = width - 16;
    const bottom = height - 49;
    const graphWidth = right - left;
    const points = chart.x.length;
    const band = graphWidth / points;
    const { low, high, gap } = verticalScale(chart);
    const x = (index) => chart.kind === "bars" ? left + band * (index + 0.5) : left + (graphWidth * index / Math.max(points - 1, 1));
    const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);
    context.font = "11px Segoe UI, system-ui, sans-serif";
    context.fillStyle = "#46596d";
    context.textAlign = "left";
    context.fillText(chart.yLabel, left, 16, graphWidth);
    context.textAlign = "right";
    for (let tick = 0; tick <= Math.round((high - low) / gap); tick += 1) {
      const level = low + gap * tick;
      const position = y(level);
      context.strokeStyle = "#dce5ed";
      context.beginPath();
      context.moveTo(left, position);
      context.lineTo(right, position);
      context.stroke();
      context.fillText(format(level), left - 6, position + 4);
    }
    context.textAlign = "center";
    const tickSpacing = chart.kind === "bars" ? (width < 420 ? 58 : 65) : 47;
    const stride = points === 101
      ? (width < 500 ? 25 : 20)
      : Math.max(1, Math.ceil(points * tickSpacing / graphWidth));
    for (let index = 0; index < points; index += stride) {
      context.fillText(String(chart.x[index]), x(index), bottom + 16, Math.max(30, tickSpacing));
    }
    context.fillText(chart.xLabel, left + graphWidth / 2, bottom + 36, graphWidth);
    if (chart.focus !== undefined) {
      context.strokeStyle = "#62758b";
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(x(chart.focus), top);
      context.lineTo(x(chart.focus), bottom);
      context.stroke();
      context.setLineDash([]);
    }

    const bars = chart.series.filter((series) => series.style !== "reference");
    const barWidth = Math.min(30, band * 0.76 / bars.length);
    chart.series.forEach((series, index) => {
      context.fillStyle = colors[index % colors.length];
      context.strokeStyle = colors[index % colors.length];
      if (chart.kind === "bars" && series.style !== "reference") {
        const offset = (bars.indexOf(series) - bars.length / 2) * barWidth;
        const zero = y(Math.max(low, Math.min(0, high)));
        series.values.forEach((value, point) => {
          if (value !== null) context.fillRect(x(point) + offset, y(value), barWidth * .9, zero - y(value));
        });
        return;
      }
      if (chart.kind !== "dots" || series.style === "reference") {
        context.lineWidth = 2.2;
        if (series.style === "reference") context.setLineDash([5, 4]);
        context.beginPath();
        let penDown = false;
        series.values.forEach((value, point) => {
          if (value === null) {
            penDown = false;
            return;
          }
          if (penDown) context.lineTo(x(point), y(value));
          else context.moveTo(x(point), y(value));
          penDown = true;
        });
        context.stroke();
        context.setLineDash([]);
      }
      if (series.style !== "reference" && (chart.kind === "dots" || points <= 12 || chart.focus !== undefined)) {
        series.values.forEach((value, point) => {
          if (value === null || (chart.focus !== undefined && point !== chart.focus)) return;
          context.beginPath();
          context.arc(x(point), y(value), 4, 0, Math.PI * 2);
          context.fill();
        });
      }
    });
  }

  function replaceTable(chart) {
    const heading = table.createTHead();
    heading.replaceChildren();
    const row = heading.insertRow();
    for (const title of [chart.xLabel, ...chart.series.map((item) => item.name)]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = title;
      row.append(cell);
    }
    const body = table.tBodies[0] ?? table.createTBody();
    body.replaceChildren();
    chart.x.forEach((value, index) => {
      const row = body.insertRow();
      row.insertCell().textContent = value;
      for (const series of chart.series) {
        row.insertCell().textContent = format(series.values[index], chart.unit);
      }
    });
  }

  function update() {
    const chart = model();
    current = chart;
    if (setting) {
      settingValue.value = chart.setting;
      setting.setAttribute("aria-valuetext", chart.setting);
    }
    if (extraSetting) {
      extraSettingValue.value = chart.extraSetting;
      extraSetting.setAttribute("aria-valuetext", chart.extraSetting);
    }
    result.textContent = chart.summary;
    canvas.setAttribute("aria-label", `${chart.yLabel} by ${chart.xLabel}`);
    legend.replaceChildren(...chart.series.map((series, index) => {
      const item = document.createElement("li");
      const swatch = document.createElement("span");
      swatch.className = `swatch${series.style === "reference" ? " reference" : ""}`;
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.setProperty("--series-color", colors[index % colors.length]);
      item.append(swatch, series.name);
      return item;
    }));
    replaceTable(chart);
    draw(chart);
  }

  for (const control of [view, setting, extraSetting].filter(Boolean)) control.addEventListener("input", update);
  if (caseCharts) canvas.closest(".plot-panel").hidden = false;
  update();
  new ResizeObserver(() => draw(current)).observe(canvas);
})();
