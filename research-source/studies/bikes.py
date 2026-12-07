from math import ceil
from zipfile import ZipFile

import matplotlib.dates as mdates
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits

from .shared import BLUE, GREEN, ORANGE, chart_style, dataset

FEATURES = [
    "hour", "weekday", "holiday", "temperature", "humidity", "wind",
    "visibility", "dew", "solar", "rain", "snow",
]


def load():
    with ZipFile(dataset("seoul-bike.zip")) as archive, archive.open("SeoulBikeData.csv") as stream:
        data = pd.read_csv(stream, encoding="latin-1")
    data.columns = [
        "date", "rentals", "hour", "temperature", "humidity", "wind",
        "visibility", "dew", "solar", "rain", "snow", "season", "holiday", "operating",
    ]
    assert len(data) == 8760
    data["date"] = pd.to_datetime(data["date"], format="%d/%m/%Y")
    data = data.loc[data["operating"].eq("Yes")].sort_values(["date", "hour"]).copy()
    data["weekday"] = data["date"].dt.dayofweek
    data["holiday"] = data["holiday"].eq("Holiday").astype(int)
    data["time"] = data["date"] + pd.to_timedelta(data["hour"], unit="h")
    data["wet"] = data["rain"].gt(0) | data["snow"].gt(0)
    data["rush"] = data["weekday"].lt(5) & data["hour"].isin([7, 8, 9, 16, 17, 18, 19])
    return data


def finite_correction(scores, alpha=0.10):
    rank = ceil((len(scores) + 1) * (1 - alpha))
    return max(0.0, float(np.partition(scores, rank - 1)[rank - 1]))


def interval_summary(y, low, high):
    below, above = np.maximum(low - y, 0), np.maximum(y - high, 0)
    width = high - low
    return np.mean((below == 0) & (above == 0)), width.mean(), (width + 20 * (below + above)).mean()


def analyze():
    data = load()
    train = data[data["date"] < "2018-07-01"]
    calibrate = data[data["date"].between("2018-07-01", "2018-08-31")]
    test = data[data["date"] >= "2018-09-01"].copy()
    keys = ["weekday", "hour"]
    climatology = train.groupby(keys)["rentals"].median().rename("baseline")
    naive = test.join(climatology, on=keys)["baseline"].fillna(train["rentals"].median())
    models = {}
    with threadpool_limits(limits=2):
        for name, spec in (("point", {"loss": "absolute_error"}), ("low", {"loss": "quantile", "quantile": 0.05}),
                           ("high", {"loss": "quantile", "quantile": 0.95})):
            model = HistGradientBoostingRegressor(
                max_iter=220, max_leaf_nodes=21, learning_rate=0.075,
                min_samples_leaf=24, l2_regularization=2, early_stopping=False,
                random_state=42, **spec,
            )
            models[name] = model.fit(train[FEATURES], train["rentals"])

    def bounds(part):
        predictions = [models[name].predict(part[FEATURES]) for name in ("low", "high")]
        return np.sort(np.maximum(predictions, 0), axis=0)

    with threadpool_limits(limits=2):
        point = models["point"].predict(test[FEATURES])
        cal_low, cal_high = bounds(calibrate)
        low, high = bounds(test)
    outcome = test["rentals"].to_numpy()
    cal_y = calibrate["rentals"].to_numpy()
    cqr = finite_correction(np.maximum(cal_low - cal_y, cal_y - cal_high))
    radius = finite_correction(np.abs(cal_y - models["point"].predict(calibrate[FEATURES])))
    intervals = {
        "Raw quantiles": (low, high),
        "Fixed-width split": (np.maximum(0, point - radius), point + radius),
        "Calibrated quantiles": (np.maximum(0, low - cqr), high + cqr),
    }
    errors = pd.DataFrame([
        {"Model": label, "MAE": mean_absolute_error(outcome, estimate),
         "RMSE": root_mean_squared_error(outcome, estimate)}
        for label, estimate in [("Weekday/hour median", naive), ("Boosted median", point)]
    ])
    diagnostics = []
    masks = {"All hours": np.ones(len(test), dtype=bool), "Dry": ~test["wet"], "Precipitation": test["wet"],
             "Weekday rush": test["rush"], "Other hours": ~test["rush"]}
    for group, mask in masks.items():
        for label, (lo, hi) in intervals.items():
            coverage, width, score = interval_summary(outcome[mask], lo[mask], hi[mask])
            diagnostics.append({"Subset": group, "Hours": int(mask.sum()), "Interval": label,
                                "Coverage (%)": coverage * 100, "Width": width, "Interval score": score})
    splits = pd.DataFrame([
        {"Split": label, "Start": part["date"].min().date(), "End": part["date"].max().date(), "Operating hours": len(part)}
        for label, part in [("Fit", train), ("Calibrate", calibrate), ("Evaluate", test)]
    ])
    return splits, errors, pd.DataFrame(diagnostics), test, point, intervals


def plot_week(test, point, intervals):
    chart_style()
    low, high = intervals["Calibrated quantiles"]
    hours = pd.date_range("2018-10-01", periods=7 * 24, freq="h")
    trace = pd.DataFrame({"Observed": test["rentals"].to_numpy(), "Median": point, "Low": low, "High": high},
                         index=pd.DatetimeIndex(test["time"])).reindex(hours)
    figure, axis = plt.subplots(figsize=(8.4, 3.6), layout="constrained")
    axis.fill_between(hours, trace["Low"], trace["High"], color=BLUE, alpha=0.18, label="90% nominal interval")
    axis.plot(hours, trace["Median"], color=BLUE, lw=1.3, label="Boosted median")
    axis.plot(hours, trace["Observed"], color=ORANGE, lw=1.25, label="Observed")
    axis.xaxis.set_major_locator(mdates.DayLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axis.set(ylabel="Rentals per hour", ylim=(0, None))
    axis.grid(axis="y")
    axis.legend(loc="upper left", ncols=3, fontsize=8)
    return figure


def plot_coverage(diagnostics):
    chart_style()
    pivot = diagnostics.pivot(index="Subset", columns="Interval", values="Coverage (%)")
    pivot = pivot.loc[["All hours", "Dry", "Precipitation", "Weekday rush", "Other hours"]]
    figure, axis = plt.subplots(figsize=(8.2, 3.5), layout="constrained")
    for marker, color, label in (("o", ORANGE, "Raw quantiles"), ("s", GREEN, "Fixed-width split"),
                                 ("D", BLUE, "Calibrated quantiles")):
        axis.plot(pivot.index, pivot[label], marker=marker, color=color, label=label)
    axis.axhline(90, color="#526174", linestyle="--", label="90% target")
    axis.set(ylabel="Test interval coverage (%)", ylim=(min(45, pivot.min().min() - 5), 102))
    axis.grid(axis="y")
    axis.legend(loc="lower right", ncols=2, fontsize=8)
    return figure
