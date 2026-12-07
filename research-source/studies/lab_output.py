"""Shared output format for the report and its companion chart."""

import numpy as np
from matplotlib import pyplot as plt

from .shared import BLUE, GREEN, ORANGE, chart_style, table


def chart(x, label, y_label, series, unit="", kind="bars", bounds=None, summary=""):
    return {
        "x": list(x), "xLabel": label, "yLabel": y_label,
        "series": [
            {"name": name, "values": [round(float(value), 5) for value in values]}
            for name, values in series
        ],
        "unit": unit, "kind": kind, "bounds": bounds, "summary": summary,
    }


def display_tables(study):
    for label, frame in study["tables"]:
        print(f"\n**{label}**\n")
        table(frame, label)


def display_plot(spec):
    chart_style()
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    x = np.arange(len(spec["x"]))
    colors = [BLUE, ORANGE, GREEN, "#6a5183"]
    series = spec["series"]
    for offset, series_data in enumerate(series):
        name, values = series_data["name"], series_data["values"]
        color = colors[offset % len(colors)]
        if spec["kind"] == "line":
            ax.plot(x, values, marker="o" if len(x) <= 18 else None, markersize=3, color=color, label=name)
        else:
            width = 0.76 / len(series)
            ax.bar(x + width * (offset - (len(series) - 1) / 2), values, width=width * .93, label=name, color=color)
    step = max(1, int(np.ceil(len(x) / 9)))
    ax.set_xticks(x[::step], spec["x"][::step], rotation=22 if any(len(str(t)) > 10 for t in spec["x"]) else 0)
    ax.set(xlabel=spec["xLabel"], ylabel=spec["yLabel"])
    if spec["bounds"]:
        ax.set_ylim(*spec["bounds"])
    if np.min([min(item["values"]) for item in series]) < 0:
        ax.axhline(0, color="#687785", linewidth=.8)
    ax.grid(axis="y")
    if len(series) > 1:
        ax.legend(fontsize=9, ncol=min(2, len(series)))
    plt.show()
