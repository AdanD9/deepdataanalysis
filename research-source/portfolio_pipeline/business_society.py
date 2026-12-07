"""Retail operations, public economics, and food science data products."""

from collections import Counter
from functools import lru_cache
from itertools import combinations
from zipfile import ZipFile

import numpy as np
import pandas as pd

from studies.lab_output import chart
from studies.shared import dataset
from .evaluation import Outcome, comparison, csv, evaluate, json_rows


@lru_cache
def purchases():
    columns = ["InvoiceNo", "InvoiceDate", "StockCode", "Quantity", "UnitPrice"]
    with ZipFile(dataset("online-retail.zip")) as archive, archive.open("Online Retail.xlsx") as sheet:
        frame = pd.read_excel(sheet, usecols=columns, dtype={"InvoiceNo": str, "StockCode": str})
    clean = frame["InvoiceDate"].notna() & frame["StockCode"].notna() & frame["Quantity"].gt(0) & frame["UnitPrice"].gt(0)
    clean &= ~frame["InvoiceNo"].str.startswith("C", na=False)
    return frame.loc[clean].copy()


def market_basket_affinity():
    lines = purchases()
    tracked = lines.loc[lines["StockCode"].str.fullmatch(r"[0-9]{5}[A-Z]?")].copy()
    cutoff = pd.Timestamp("2011-09-01")
    early = tracked.loc[tracked["InvoiceDate"].lt(cutoff)]
    late = tracked.loc[tracked["InvoiceDate"].ge(cutoff)]
    popular = set(early.drop_duplicates(["InvoiceNo", "StockCode"])["StockCode"].value_counts().head(60).index)

    def baskets(frame):
        singles, pairs = Counter(), Counter()
        for _, items in frame.groupby("InvoiceNo")["StockCode"]:
            unique = sorted(set(items) & popular)
            singles.update(unique)
            pairs.update(combinations(unique, 2))
        return frame["InvoiceNo"].nunique(), singles, pairs

    def lift(pair, statistics):
        invoices, singles, pairs = statistics
        return invoices * pairs[pair] / (singles[pair[0]] * singles[pair[1]]) if singles[pair[0]] * singles[pair[1]] else 0.

    training, testing = baskets(early), baskets(late)
    top = sorted((pair for pair, count in training[2].items() if count >= 20),
                 key=lambda pair: (-lift(pair, training), pair))[:12]
    rows = [(f"{left} + {right}", training[2][left, right], testing[2][left, right],
             lift((left, right), training), lift((left, right), testing)) for left, right in top]
    sustained = sum(row[-1] > 1 for row in rows)
    takeaway = f"{sustained} of the {len(rows)} training-period pairs still had lift above 1 after September 1."
    return comparison(rows, ["Product pair", "Earlier baskets", "Later baskets", "Earlier lift", "Later lift"],
        x="Product pair", y="Co-occurrence lift", series=(("Earlier lift", "Earlier lift"), ("Later lift", "Later lift")),
        takeaway=takeaway, name="Training-ranked pairs retested on later baskets",
        counts={"fit_invoices": int(training[0]), "test_invoices": int(testing[0])})


def seasonal_retail_demand():
    lines = purchases()
    weekly = lines.resample("W-SUN", on="InvoiceDate")["Quantity"].sum().iloc[1:-1]
    history = weekly.shift()
    horizon = pd.DataFrame({"Units": weekly, "Previous week": history, "4-week median": history.rolling(4).median(),
        "8-week mean": history.rolling(8).mean()}).dropna()
    test = horizon.iloc[-int(np.ceil(len(horizon) * .25)):].copy()
    columns = ["Previous week", "4-week median", "8-week mean"]
    table = pd.DataFrame([(name, (test["Units"] - test[name]).abs().mean(), (test[name] - test["Units"]).mean())
                          for name in columns], columns=["Forecast", "MAE (units)", "Bias (units)"])
    best = table.loc[table["MAE (units)"].idxmin()]
    takeaway = f"Over {len(test)} late-period weeks, {best['Forecast']} had the lowest average error, {best['MAE (units)']:,.0f} units."
    views = {"Late-period forecasts": chart(test.index.strftime("%b %d"), "Week ending", "Recorded items",
        [("Observed", test["Units"]), *[(name, test[name]) for name in columns]], kind="line", summary=takeaway)}
    return Outcome(takeaway, {"Walk-forward error": table, "Held-out weekly unit forecasts": test.reset_index()}, views,
                   {"earlier_weeks": len(horizon) - len(test), "test_weeks": len(test)})


def orange_juice_choice():
    fields = ("PriceDiff", "LoyalCH", "PctDiscMM", "PctDiscCH", "WeekofPurchase", "Store7", "Purchase")
    frame = csv("orange-juice.csv", fields)
    frame["choose_ch"] = frame["Purchase"].eq("CH").astype(int)
    return evaluate(frame, "choose_ch", numeric=fields[:4], categorical=("Store7",), binary=True,
                    order=frame["WeekofPurchase"], audit=frame["Store7"].map({"Yes": "Store 7", "No": "Other store"}))


def in_store_sales_drivers():
    numeric = ("CompPrice", "Income", "Advertising", "Population", "Price", "Age", "Education")
    categories = ("ShelveLoc", "Urban", "US")
    frame = csv("carseat-sales.csv", (*numeric, *categories, "Sales"))
    return evaluate(frame, "Sales", numeric=numeric, categorical=categories, audit=frame["ShelveLoc"], unit=" thousand units")


def wage_gap_decomposition():
    frame = csv("wages.csv", ("wage", "occupation", "union"))
    raw = frame.groupby(["occupation", "union"])["wage"].agg(["size", "mean"])
    n, means = raw["size"].unstack(), raw["mean"].unstack()
    if n.isna().any().any():
        raise ValueError("Each occupation needs both union groups for this decomposition.")
    share = n / n.sum(axis=0)
    within = (means["yes"] - means["no"]) * (share["yes"] + share["no"]) / 2
    mix = (share["yes"] - share["no"]) * (means["yes"] + means["no"]) / 2
    gap = (share["yes"] * means["yes"] - share["no"] * means["no"]).sum()
    assert np.isclose(gap, within.sum() + mix.sum())
    parts = [("Within occupations", within.sum()), ("Occupation mix", mix.sum()), ("Observed gap", gap)]
    takeaway = f"The average hourly gap was {gap:.2f} dollars. Comparing workers within occupations accounted for {within.sum():.2f} dollars of it."
    outcome = comparison(parts, ["Component", "Hourly wage difference"], x="Component", y="Dollars per hour",
        series=(("Amount", "Hourly wage difference"),), takeaway=takeaway, name="Union wage gap decomposition",
        counts={"survey_records": len(frame)})
    outcome.tables["Occupation contributions"] = pd.DataFrame({"Occupation": n.index, "Union records": n["yes"].values,
        "Nonunion records": n["no"].values, "Within": within.values, "Mix": mix.values})
    return outcome


def college_distance_and_schooling():
    numeric = ("score", "distance", "tuition", "unemp", "wage")
    categories = ("fcollege", "mcollege", "income", "urban", "region")
    frame = csv("college-access.csv", (*numeric, *categories, "education"))
    bands = pd.cut(frame["distance"], [-np.inf, 1, 2, 5, np.inf],
                   labels=["≤10 miles", "10–20 miles", "20–50 miles", ">50 miles"])
    outcome = evaluate(frame, "education", numeric=numeric, categorical=categories, audit=bands, unit=" years")
    groups = frame.assign(Distance=bands).groupby("Distance", observed=True)["education"].agg(["size", "mean"]).reset_index()
    groups.columns = ["Distance", "Students", "Average education (years)"]
    outcome.tables["Observed educational attainment by distance"] = groups
    return outcome


def seat_belt_policy():
    frame = csv("seat-belts.csv", ("state", "year", "fatalities", "enforce")).sort_values(["state", "year"])
    frame["rate"] = 100 * frame["fatalities"]
    frame["primary"] = frame["enforce"].eq("primary").astype(float)
    frame["secondary"] = frame["enforce"].eq("secondary").astype(float)
    outcome = frame["rate"].to_numpy()
    rows = []
    for title, labels in (("Pooled", []), ("State effects", ["state"]), ("State + year effects", ["state", "year"])):
        controls = (pd.get_dummies(frame[labels].astype(str), drop_first=True, dtype=float).to_numpy()
                    if labels else np.empty((len(frame), 0)))
        design = np.column_stack([np.ones(len(frame)), frame["primary"], frame["secondary"], controls])
        coefficients = np.linalg.lstsq(design, outcome, rcond=None)[0]
        residual = outcome - design @ coefficients
        scores = pd.DataFrame(design * residual[:, None]).groupby(frame["state"].to_numpy()).sum().to_numpy()
        bread = np.linalg.pinv(design.T @ design)
        adjustment = len(scores) / (len(scores) - 1) * (len(frame) - 1) / (len(frame) - design.shape[1])
        uncertainty = np.sqrt((bread @ scores.T @ scores @ bread)[1, 1] * adjustment)
        rows.append((title, coefficients[1], coefficients[1] - 1.96 * uncertainty, coefficients[1] + 1.96 * uncertainty))
    takeaway = f"The primary-enforcement coefficient moved from {rows[0][1]:+.2f} pooled to {rows[-1][1]:+.2f} with state and year effects."
    return comparison(rows, ["Specification", "Estimate", "95% lower", "95% upper"],
        x="Specification", y="Difference per 100 million miles", series=(("Primary enforcement coefficient", "Estimate"),),
        takeaway=takeaway, name="Fatality-rate estimates with state-clustered intervals",
        counts={"state_years": len(frame), "state_panels": frame["state"].nunique()})


def barley_variety_trials():
    frame = json_rows("barley-yields.json", ("site", "year", "variety", "yield"))
    panel = frame.pivot(index=["site", "year"], columns="variety", values="yield").dropna()
    relative = panel.div(panel.mean(axis=1), axis=0)
    means = relative.mean().sort_values(ascending=False)
    jackknife = (relative.sum(axis=0) - relative) / (len(panel) - 1)
    best = means.index[0]
    lead_count = int((jackknife.idxmax(axis=1) == best).sum())
    takeaway = (f"{best} had the highest average yield relative to its trial block. It stayed first when "
                f"{lead_count} of {len(panel)} site-year blocks were individually omitted.")
    rows = [(variety, 100 * average, 100 * jackknife[variety].min(), 100 * jackknife[variety].max())
            for variety, average in means.items()]
    return comparison(rows, ["Variety", "Relative yield (%)", "Leave-one-block low", "Leave-one-block high"],
        x="Variety", y="Mean yield as % of trial average", series=(("Relative yield", "Relative yield (%)"),),
        takeaway=takeaway, name="Multi-site variety performance and stability",
        counts={"site_year_blocks": len(panel), "varieties": panel.shape[1]})


def feed_and_chick_growth():
    data = csv("chick-growth.csv", ("Chick", "Diet", "Time", "weight"))
    panel = data.pivot(index=["Chick", "Diet"], columns="Time", values="weight")
    complete = panel.dropna(subset=[0, 21])
    gains = complete[21] - complete[0]
    rng = np.random.default_rng(42)
    rows = []
    for diet, values in gains.groupby("Diet"):
        array = values.to_numpy()
        low, high = np.quantile(rng.choice(array, (1400, len(array)), replace=True).mean(axis=1), [.025, .975])
        rows.append((f"Diet {diet}", len(panel.xs(diet, level="Diet")), len(array), array.mean(), low, high))
    top = max(rows, key=lambda row: row[3])
    takeaway = f"{top[0]} had the highest observed 21-day mean gain, {top[3]:.1f} g among chicks with both weights."
    return comparison(rows, ["Feed", "Enrolled", "Paired endpoints", "Mean gain (g)", "95% low", "95% high"],
        x="Feed", y="Mean day-21 weight gain (g)", series=(("Paired mean gain", "Mean gain (g)"),), takeaway=takeaway,
        name="Day-zero to day-21 weight change", counts={"chicks": len(panel), "complete_pairs": len(complete)})
