"""Five studies about estimates, weighting, and which comparisons are fair."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from .lab_output import chart
from .shared import dataset


def _slope(x, y):
    x = x - x.mean()
    return float(np.sum(x * (y - y.mean())) / np.sum(x * x))


def batting():
    columns = ["playerID", "yearID", "lgID", "AB", "H"]
    raw = pd.read_csv(dataset("lahman-batting.csv"), usecols=columns)
    majors = raw.loc[raw["lgID"].isin(["AL", "NL"]) & raw["yearID"].between(1990, 2020)]
    seasons = majors.groupby(["playerID", "yearID"], as_index=False)[["AB", "H"]].sum()
    later = seasons.rename(columns={"AB": "Next AB", "H": "Next H"}).assign(yearID=lambda frame: frame.yearID - 1)
    pairs = seasons.merge(later, on=["playerID", "yearID"], validate="one_to_one")
    pairs = pairs.loc[pairs["AB"].ge(20) & pairs["Next AB"].ge(100)].copy()
    pairs["Next rate"] = pairs["Next H"] / pairs["Next AB"]
    historic = seasons.loc[seasons["yearID"].le(2004)]
    prior = historic["H"].sum() / historic["AB"].sum()
    grid = [0, 25, 75, 150, 300, 600, 1200, 2400]

    def error(frame, strength):
        predicted = (frame["H"] + strength * prior) / (frame["AB"] + strength)
        return 1000 * np.abs(predicted - frame["Next rate"]).mean()

    tuning, testing = pairs.loc[pairs["yearID"].le(2003)], pairs.loc[pairs["yearID"].between(2005, 2019)]
    tuned = [error(tuning, value) for value in grid]
    selected = grid[int(np.argmin(tuned))]
    observed = [error(testing, value) for value in grid]
    bins = {"20–100 AB": testing["AB"].le(100), "101–299 AB": testing["AB"].between(101, 299),
            "300+ AB": testing["AB"].ge(300)}
    rows = [("All hitters", len(testing), error(testing, 0), error(testing, selected))]
    for label, mask in bins.items():
        part = testing.loc[mask]
        rows.append((label, len(part), error(part, 0), error(part, selected)))
    groups = pd.DataFrame(rows, columns=["First-season volume", "Pairs", "Raw MAE (points)", "Shrunk MAE (points)"])
    fit = pd.DataFrame({"Prior at-bats": grid, "Tuning MAE": tuned, "Test MAE": observed})
    takeaway = (f"Tuning selected {selected} prior at-bats. Across {len(testing):,} test-season pairs, "
                f"MAE moved from {rows[0][2]:.1f} to {rows[0][3]:.1f} batting-average points.")
    plots = {
        "groups": chart(groups["First-season volume"], "At-bats in the first season", "Next-season MAE (points)",
            [("Raw average", groups["Raw MAE (points)"]), ("Shrunk average", groups["Shrunk MAE (points)"])],
            summary=takeaway),
        "tuning": chart([str(value) for value in grid], "Prior at-bats", "MAE (points)",
            [("Tuning years", tuned), ("Test years", observed)], kind="line",
            summary=f"The selected value, {selected}, minimizes tuning error before the test years are examined."),
    }
    return {"tables": [("Performance by sample size", groups), ("Choice of prior strength", fit)],
            "plots": plots, "takeaway": takeaway}


def penguins():
    raw = pd.read_csv(dataset("penguins.csv"))
    features = ["flipper_length_mm", "body_mass_g"]
    complete = raw.dropna(subset=features)
    groups = {name: rows[features].to_numpy() for name, rows in complete.groupby("species")}
    names = ["Pooled", "Within species", *groups]

    def estimate(parts):
        combined = np.concatenate(parts)
        centered = np.concatenate([group - group.mean(axis=0) for group in parts])
        return 10 * np.array([_slope(*combined.T), _slope(*centered.T), *[_slope(*part.T) for part in parts]])

    parts = list(groups.values())
    estimate_values = estimate(parts)
    rng = np.random.default_rng(44)
    draws = np.stack([estimate([group[rng.integers(len(group), size=len(group))] for group in parts]) for _ in range(900)])
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    slopes = pd.DataFrame({"Comparison": names, "Penguins": [len(complete)] * 2 + [len(group) for group in parts],
        "Grams per 10 mm": estimate_values, "Bootstrap low": lower, "Bootstrap high": upper})
    averages = complete.groupby("species", as_index=False)[features].mean()
    takeaway = f"The pooled slope was {estimate_values[0]:.0f} grams per 10 mm; centering by species gave {estimate_values[1]:.0f}."
    plots = {
        "slopes": chart(names, "How penguins are grouped", "Grams per 10 mm", [("Slope", estimate_values)], summary=takeaway),
        "mass": chart(groups.keys(), "Species", "Average body mass (g)", [("Mean mass", averages["body_mass_g"])],
                      summary="Species differ in typical body mass, which helps explain the pooled relationship."),
        "flippers": chart(groups.keys(), "Species", "Average flipper length (mm)", [("Mean length", averages["flipper_length_mm"])],
                          summary="The pooled model mixes these differences between species with differences within them."),
    }
    return {"tables": [("Flipper-length slopes with within-species bootstrap intervals", slopes),
                        ("Average measurements by species", averages)], "plots": plots, "takeaway": takeaway}


def gapminder():
    data = pd.read_csv(dataset("gapminder.tsv"), sep="	")
    yearly = []
    for year, rows in data.groupby("year"):
        yearly.append((year, len(rows), np.average(rows["lifeExp"], weights=rows["pop"]), rows["lifeExp"].mean()))
    trend = pd.DataFrame(yearly, columns=["Year", "Countries", "Population weighted", "Country weighted"])
    early, late = (data.loc[data["year"].eq(year)].set_index("country").sort_index() for year in (1952, 2007))
    assert early.index.equals(late.index) and len(early) == 142
    w0, w1 = (frame["pop"] / frame["pop"].sum() for frame in (early, late))
    l0, l1 = early["lifeExp"], late["lifeExp"]
    within = float(((l1 - l0) * (w1 + w0) / 2).sum())
    mix = float(((w1 - w0) * (l1 + l0) / 2).sum())
    overall = float((w1 * l1 - w0 * l0).sum())
    assert np.isclose(within + mix, overall)
    decomposition = pd.DataFrame({"Component": ["Within countries", "Population mix", "Net change"],
                                  "Years": [within, mix, overall]})
    regions = []
    for name in sorted(data["continent"].unique()):
        a, b = early[early["continent"] == name], late[late["continent"] == name]
        means = [np.average(part["lifeExp"], weights=part["pop"]) for part in (a, b)]
        regions.append((name, len(a), *means, means[1] - means[0]))
    region = pd.DataFrame(regions, columns=["Continent", "Countries", "1952 weighted", "2007 weighted", "Change"])
    takeaway = f"Across 142 countries, the population-weighted average rose by {overall:.1f} years. Within-country gains contributed {within:.1f} years."
    plots = {
        "trend": chart([str(year) for year in trend["Year"]], "Year", "Life expectancy (years)",
            [(name, trend[name]) for name in ["Population weighted", "Country weighted"]], kind="line",
            summary="Equal country weights and population weights answer two different questions about the same sample."),
        "change": chart(["Within", "Mix", "Net"], "Component", "Change (years)", [("Years", decomposition["Years"])], summary=takeaway),
        "regions": chart(region["Continent"], "Continent", "Change (years)", [("Weighted change", region["Change"])],
            summary="Each region uses its own population weights in both endpoint years."),
    }
    return {"tables": [("Endpoints and weighting decomposition", decomposition), ("Changes by continent", region)],
            "plots": plots, "takeaway": takeaway}


def cars():
    columns = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "year", "origin", "name"]
    with ZipFile(dataset("auto-mpg.zip")) as source:
        data = pd.read_csv(source.open("auto-mpg.data"), sep=r"\s+", header=None, names=columns, na_values=["?"])
    data["year"] += 1900
    region = data["origin"].map({1: "USA", 2: "Europe", 3: "Japan"})
    data["region"] = region
    year = data["year"].to_numpy()
    target = data["mpg"].to_numpy()
    covariates = pd.get_dummies(data[["cylinders", "region"]], columns=["cylinders", "region"], drop_first=True, dtype=float)
    base = np.column_stack([np.ones(len(data)), year - 1970])
    adjusted = np.column_stack([base, data["weight"].to_numpy() / 1000, covariates.to_numpy()])
    assert len(data) == 398 and region.notna().all()

    def estimates(rows):
        return np.array([np.linalg.lstsq(design[rows], target[rows], rcond=None)[0][1] for design in (base, adjusted)])

    fit = estimates(np.arange(len(data)))
    blocks = [np.flatnonzero(year == value) for value in sorted(set(year))]
    rng = np.random.default_rng(12)
    boot = np.stack([estimates(np.concatenate([rng.choice(block, len(block), replace=True) for block in blocks])) for _ in range(600)])
    low, high = np.quantile(boot, [.025, .975], axis=0)
    result = pd.DataFrame({"Regression": ["Year only", "Weight, cylinders, origin"],
        "MPG per model year": fit, "Bootstrap low": low, "Bootstrap high": high})
    series = data.groupby("year", as_index=False)["mpg"].mean()
    summaries = []
    for label, part in [("1970–74", data.loc[data["year"].le(1974)]), ("1978–82", data.loc[data["year"].ge(1978)])]:
        for name, rows in part.groupby("region"):
            summaries.append((label, name, len(rows), rows["mpg"].mean(), rows["weight"].mean()))
    group = pd.DataFrame(summaries, columns=["Period", "Origin", "Models", "Mean MPG", "Mean weight (lb)"])
    takeaway = f"The year-only slope was {fit[0]:.2f} MPG per model year; adjusting for weight, cylinders, and origin gave {fit[1]:.2f}."
    pivot = group.pivot(index="Origin", columns="Period", values="Mean MPG")
    plots = {
        "trend": chart([str(value) for value in series["year"]], "Model year", "Mean MPG", [("Sample average", series["mpg"])],
            kind="line", summary="These are unweighted means among vehicle models in the data."),
        "slope": chart(["Year only", "Adjusted"], "Regression", "MPG per model year", [("Year slope", fit)], summary=takeaway),
        "origin": chart(pivot.index, "Origin", "Mean MPG", [(name, pivot[name]) for name in pivot.columns],
            summary="Both periods include vehicles from all three origins."),
    }
    return {"tables": [("Year slopes and within-year bootstrap intervals", result), ("Fleet composition by period", group)],
            "plots": plots, "takeaway": takeaway}


def co2():
    source = pd.read_csv(dataset("mauna-loa.csv"), parse_dates=["date"], date_format="%Y%m%d")
    readings = source.set_index("date")["co2"].sort_index()
    monthly = readings.resample("MS").mean().rename("CO₂").reset_index()
    monthly["Year"] = monthly["date"].dt.year
    monthly["Month"] = monthly["date"].dt.month
    monthly = monthly.dropna()
    block = monthly.loc[monthly["Year"].ge(1965)].copy()
    block = block.loc[block.groupby("Year")["CO₂"].transform("size").eq(12)].copy()
    assert block["Year"].nunique() == 37
    annual = block.groupby("Year", as_index=False)["CO₂"].mean()
    block["Anomaly"] = block["CO₂"] - block.groupby("Year")["CO₂"].transform("mean")
    seasons = block.groupby("Month", as_index=False)["Anomaly"].mean()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasons["Month"] = month_names
    windows = [(1965, 1974), (1975, 1984), (1985, 1994), (1995, 2001)]
    slopes = []
    for start, end in windows:
        part = annual.loc[annual["Year"].between(start, end)]
        slopes.append((f"{start}–{end}", len(part), _slope(part["Year"].to_numpy(), part["CO₂"].to_numpy())))
    growth = pd.DataFrame(slopes, columns=["Years", "Annual observations", "Trend (ppm/year)"])
    annual_change = annual["CO₂"].iloc[-1] - annual["CO₂"].iloc[0]
    seasonal_range = seasons["Anomaly"].max() - seasons["Anomaly"].min()
    takeaway = f"The annual mean increased by {annual_change:.1f} ppm from 1965 to 2001. The average seasonal peak-to-trough swing was {seasonal_range:.1f} ppm."
    plots = {
        "annual": chart([str(year) for year in annual["Year"]], "Year", "Annual mean CO₂ (ppm)",
            [("Mauna Loa", annual["CO₂"])], kind="line", bounds=[310, 375], summary=takeaway),
        "season": chart(month_names, "Month", "Mean departure from annual level (ppm)",
            [("Seasonal anomaly", seasons["Anomaly"])], kind="line", summary="Subtracting each year's mean makes the monthly cycle visible."),
        "growth": chart(growth["Years"], "Fit window", "Trend (ppm/year)", [("Trend", growth["Trend (ppm/year)"])],
            summary="Each rate is a separate least-squares fit to annual means within that window."),
    }
    return {"tables": [("Annual trend by fit window", growth), ("Average seasonal cycle", seasons)],
            "plots": plots, "takeaway": takeaway}
