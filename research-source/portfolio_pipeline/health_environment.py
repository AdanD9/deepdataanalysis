"""Cohort, environmental, and transportation data products."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

from studies.lab_output import chart
from studies.shared import dataset
from .evaluation import Outcome, comparison, csv, evaluate, json_rows


def diabetes_progression():
    frame = load_diabetes(as_frame=True, scaled=False).frame
    return evaluate(frame, "target", numeric=("age", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"),
                    audit=pd.cut(frame["bmi"], [0, 25, 30, 65], labels=["Below 25", "25–30", "Above 30"]))


def heart_failure_outcomes():
    with ZipFile(dataset("heart-failure.zip")) as archive:
        with archive.open("heart_failure_clinical_records_dataset.csv") as stream:
            data = pd.read_csv(stream)
    outcome = evaluate(data, "DEATH_EVENT",
        numeric=("age", "ejection_fraction", "serum_creatinine", "serum_sodium", "platelets", "creatinine_phosphokinase",
                 "anaemia", "diabetes", "high_blood_pressure", "smoking"), binary=True,
        audit=data["age"].ge(65).map({True: "65 years or older", False: "Younger than 65"}))
    outcome.tables["Observed follow-up by recorded event"] = data.groupby("DEATH_EVENT", as_index=False).agg(
        Records=("time", "size"), **{"Median follow-up days": ("time", "median")})
    return outcome


def doctor_visit_demand():
    cols = ("age", "income", "illness", "reduced", "health")
    frame = csv("doctor-visits.csv", (*cols, "visits", "nchronic", "lchronic"))
    outcome = evaluate(frame, "visits", numeric=cols, categorical=("nchronic", "lchronic"), poisson=True)
    visit_counts = frame["visits"].value_counts().sort_index()
    outcome.tables["Observed survey count distribution"] = pd.DataFrame(
        {"Visits": visit_counts.index, "Survey records": visit_counts.values})
    return outcome


def prenatal_birth_weight():
    fields = ("bwt", "age", "lwt", "smoke", "ptl")
    frame = csv("birth-weight.csv", fields).dropna(subset=fields)
    target = frame["bwt"].to_numpy()
    x = np.column_stack([np.ones(len(frame)), frame[["smoke", "age", "lwt", "ptl"]]])
    coef = np.linalg.lstsq(x, target, rcond=None)[0][1]
    rng = np.random.default_rng(42)
    coefficients = []
    for _ in range(1000):
        idx = rng.integers(len(frame), size=len(frame))
        coefficients.append(np.linalg.lstsq(x[idx], target[idx], rcond=None)[0][1])
    interval = np.quantile(coefficients, [.025, .975])
    groups = [("All records", frame), ("Under 130 lb", frame[frame["lwt"].lt(130)]),
              ("130 lb or above", frame[frame["lwt"].ge(130)])]
    rows = []
    for label, subset in groups:
        summary = subset.groupby("smoke")["bwt"].agg(["size", "mean"])
        rows.append((label, summary.loc[0, "size"], summary.loc[1, "size"],
                     summary.loc[0, "mean"], summary.loc[1, "mean"]))
    takeaway = f"The adjusted difference associated with recorded smoking was {coef:+.0f} g in this historical cohort."
    outcome = comparison(rows, ["Recorded maternal weight", "N nonsmoking", "N smoking", "Mean nonsmoking", "Mean smoking"],
        x="Recorded maternal weight", y="Mean birth weight (g)", series=(("Nonsmoking", "Mean nonsmoking"), ("Smoking", "Mean smoking")),
        takeaway=takeaway, name="Birth-weight differences by maternal weight", counts={"births": len(frame)})
    outcome.tables["Adjusted association"] = pd.DataFrame({"Coefficient (g)": [coef], "95% low": [interval[0]], "95% high": [interval[1]]})
    return outcome


def sleep_loss_reaction_time():
    observations = csv("sleep-study.csv", ("Subject", "Days", "Reaction"))
    panel = observations.pivot(index="Subject", columns="Days", values="Reaction").dropna()
    if not {0, 4, 9} <= set(panel.columns):
        raise ValueError("The paired analysis requires days 0, 4, and 9.")
    changes = panel.subtract(panel[0], axis=0)
    rng = np.random.default_rng(42)
    draws = changes.to_numpy()[rng.integers(len(panel), size=(1500, len(panel)))].mean(axis=1)
    low, high = np.quantile(draws, [.025, .975], axis=0)
    average = changes.mean()
    result = pd.DataFrame({"Day": average.index, "Mean paired change (ms)": average.values, "95% low": low, "95% high": high})
    trajectory = panel[[0, 4, 9]].assign(**{"Day 9 change": changes[9]}).reset_index()
    trajectory.columns = ["Subject", "Day 0 (ms)", "Day 4 (ms)", "Day 9 (ms)", "Day 9 change (ms)"]
    takeaway = f"Across {len(panel)} people with all measurements, mean reaction time rose by {average[9]:.1f} ms from day 0 to day 9."
    figure = chart(result["Day"], "Study day", "Increase from day zero (ms)",
        [(column, result[column]) for column in result.columns[1:]], kind="line", summary=takeaway)
    return Outcome(takeaway, {"Paired change and participant bootstrap": result, "Selected participant checkpoints": trajectory},
                   {"Paired change": figure}, {"participants": len(panel), "measurements": len(observations)})


def electricity_demand_and_heat():
    frame = csv("electricity-daily.csv", ("Demand", "Temperature", "WorkDay"))
    frame["heating_degrees"] = (18 - frame["Temperature"]).clip(lower=0)
    frame["cooling_degrees"] = (frame["Temperature"] - 18).clip(lower=0)
    return evaluate(frame, "Demand", numeric=("heating_degrees", "cooling_degrees", "WorkDay"),
                    order=pd.Series(np.arange(1, len(frame) + 1)),
                    audit=frame["WorkDay"].map({0: "Non-workday", 1: "Workday"}))


def el_nino_anomaly():
    raw = csv("el-nino.csv", ("YEAR",))
    temperatures = raw.set_index("YEAR").stack().rename("temp").reset_index()
    temperatures.columns = ["Year", "Month code", "temp"]
    month_number = {name: index for index, name in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1)}
    temperatures["Month"] = temperatures["Month code"].map(month_number)
    temperatures = temperatures.sort_values(["Year", "Month"])
    training = temperatures["Year"].lt(2000)
    normal = temperatures.loc[training].groupby("Month")["temp"].mean()
    temperatures["anomaly"] = temperatures["temp"] - temperatures["Month"].map(normal)
    temperatures["previous"] = temperatures["anomaly"].shift()
    fit = temperatures.loc[training].dropna()
    heldout = temperatures.loc[~training].copy()
    slope, intercept = np.polyfit(fit["previous"], fit["anomaly"], 1)
    current = heldout["anomaly"].to_numpy()
    options = {"Monthly climatology": np.zeros(len(heldout)), "Previous anomaly": heldout["previous"].to_numpy(),
               "Lag-1 regression": intercept + slope * heldout["previous"].to_numpy()}
    score = pd.DataFrame([(name, np.abs(prediction - current).mean()) for name, prediction in options.items()],
                         columns=["Forecast", "MAE (°C)"])
    takeaway = (f"On {len(heldout)} months since 2000, monthly climatology had MAE {score.iloc[0, 1]:.2f} °C "
                f"and lag-1 regression had MAE {score.iloc[2, 1]:.2f} °C.")
    months = heldout["Year"].astype(str) + "-" + heldout["Month"].astype(str).str.zfill(2)
    plots = {"Test anomalies": chart(months, "Held-out month", "Anomaly (°C)",
              [("Observed", current), ("Lag-1 regression", options["Lag-1 regression"])], kind="line", summary=takeaway)}
    seasonal = normal.rename("Training mean temperature (°C)").reset_index()
    return Outcome(takeaway, {"One-month forecast error": score, "Frozen monthly climatology": seasonal},
                   plots, {"fit_months": len(fit), "test_months": len(heldout)})


def urban_ozone_and_heat():
    frame = csv("air-quality.csv", ("Ozone", "Solar.R", "Wind", "Temp", "Month", "Day"))
    frame = frame.dropna(subset=["Ozone"]).rename(columns={"Solar.R": "solar_radiation", "Wind": "wind_mph", "Temp": "temp_f"})
    return evaluate(frame, "Ozone", numeric=("solar_radiation", "wind_mph", "temp_f"),
                    order=frame["Month"], audit=frame["Month"].map({5: "May", 6: "June", 7: "July", 8: "August", 9: "September"}),
                    unit=" ppb")


def flight_arrival_delays():
    fields = ("date", "delay", "distance", "origin", "destination")
    frame = json_rows("flight-delays.json", fields).dropna(subset=fields).copy()
    clock = pd.to_datetime(frame["date"], format="%Y/%m/%d %H:%M")
    frame["hour"] = clock.dt.hour
    frame["day_of_week"] = clock.dt.dayofweek
    frame["delayed"] = frame["delay"].ge(15).astype(int)
    return evaluate(frame, "delayed", numeric=("distance", "hour", "day_of_week"), categorical=("origin", "destination"),
                    order=clock.dt.strftime("%Y-%m-%d"), binary=True,
                    audit=pd.cut(frame["distance"], [0, 500, 1250, 6000], labels=["Short", "Medium", "Long"]))


def airport_network_connectivity():
    frame = csv("airport-routes.csv", ("origin", "destination", "count")).dropna()
    routes = frame.groupby(["origin", "destination"], as_index=False)["count"].sum()
    routes = routes.loc[routes["count"].gt(0) & routes["origin"].ne(routes["destination"])].copy()
    routes["share"] = routes["count"] / routes.groupby("origin")["count"].transform("sum")
    routes["share_squared"] = routes["share"].pow(2)
    destinations = routes.groupby("origin", as_index=False).agg(
        Routes=("destination", "size"), Flights=("count", "sum"), HHI=("share_squared", "sum"))
    destinations["Effective destinations"] = 1 / destinations["HHI"]
    busiest = destinations.nlargest(12, "Flights")
    first = busiest.iloc[0]
    takeaway = (f"{first['origin']} led this snapshot by flight count. Its {int(first['Routes'])} nonstop destinations "
                f"had the same concentration as {first['Effective destinations']:.1f} equal-sized routes.")
    plot = chart(busiest["origin"], "Airports with the most recorded flights", "Destination count",
        [(name, busiest[name]) for name in ("Routes", "Effective destinations")], summary=takeaway)
    return Outcome(takeaway, {"Busiest origins and destination concentration": busiest,
                              "Outbound coverage by airport": destinations}, {"Route reach and concentration": plot},
                   {"origins": len(destinations), "routes": len(routes)})


def gas_prices_and_driving():
    data = json_rows("driving-and-gas.json", ("year", "miles", "gas")).sort_values("year")
    changes = data[["year", "gas", "miles"]].assign(
        gas_change=data["gas"].diff(), mileage_change=data["miles"].diff()).dropna()
    x, y = changes["gas_change"].to_numpy(), changes["mileage_change"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    rng = np.random.default_rng(42)
    diagnostics = []
    # Resample consecutive five-year blocks to preserve local serial dependence.
    for _ in range(900):
        start = rng.integers(0, len(changes) - 4, size=int(np.ceil(len(changes) / 5)))
        take = (start[:, None] + np.arange(5)).ravel()[:len(changes)]
        diagnostics.append(np.polyfit(x[take], y[take], 1)[0])
    low, high = np.quantile(diagnostics, [.025, .975])
    takeaway = f"The within-period change in gas price and change in miles had a correlation of {np.corrcoef(x, y)[0, 1]:.2f}."
    stats = pd.DataFrame({"Pairs": [len(x)], "Slope": [slope], "Intercept": [intercept], "95% low": [low], "95% high": [high]})
    views = {
        "Annual mileage change": chart(changes["year"], "Year", "Change in recorded miles",
                                       [("Mileage change", y)], kind="line", summary=takeaway),
        "Annual gas price change": chart(changes["year"], "Year", "Change in gas-price series",
                                         [("Gas price change", x)], kind="line"),
    }
    return Outcome(takeaway, {"First-difference regression and block bootstrap": stats, "Year-over-year changes": changes},
                   views, {"annual_changes": len(x)})
