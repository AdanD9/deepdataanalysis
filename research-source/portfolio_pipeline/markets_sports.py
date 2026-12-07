"""Historical market and sports data products."""

from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from studies.lab_output import chart
from studies.shared import dataset
from .evaluation import Outcome, comparison, csv, evaluate, json_rows


def credit_risk_benchmark():
    with ZipFile(dataset("credit-risk.zip")) as archive, archive.open("SouthGermanCredit.asc") as stream:
        data = pd.read_csv(stream, sep=r"\s+")
    data = data.rename(columns={"laufkont": "checking_code", "moral": "credit_history_code", "verw": "purpose_code",
        "sparkont": "savings_code", "laufzeit": "duration_months", "hoehe": "coded_amount", "rate": "installment_band"})
    data["adverse_outcome"] = 1 - data["kredit"]
    categories = ("checking_code", "credit_history_code", "purpose_code", "savings_code")
    for name in categories:
        data[name] = data[name].astype(str)
    return evaluate(data, "adverse_outcome", numeric=("duration_months", "coded_amount", "installment_band"),
                    categorical=categories, binary=True, audit=data["duration_months"].ge(24).map(
                        {True: "24 months or more", False: "Under 24 months"}))


@lru_cache
def market_returns():
    data = csv("historical-stocks.csv", ("date", "symbol", "price"))
    data["month"] = pd.to_datetime(data["date"], format="%b %d %Y")
    price = data.pivot(index="month", columns="symbol", values="price").sort_index()
    if (price.dropna(how="all") <= 0).any().any():
        raise ValueError("Monthly closing values must be positive.")
    return price.pct_change(fill_method=None).dropna()


def equity_volatility():
    wide = market_returns()
    series = []
    for symbol in wide:
        magnitude = wide[symbol].abs()
        series.append(pd.DataFrame({
            "month": wide.index.to_period("M").astype(str), "symbol": symbol, "absolute_return": 100 * magnitude,
            "prior_abs_return": 100 * magnitude.shift(), "prior_3_month_vol": 100 * magnitude.shift().rolling(3).mean(),
            "prior_6_month_vol": 100 * magnitude.shift().rolling(6).mean(),
        }))
    frame = pd.concat(series).dropna().reset_index(drop=True)
    return evaluate(frame, "absolute_return", numeric=("prior_abs_return", "prior_3_month_vol", "prior_6_month_vol"),
                    categorical=("symbol",), order=frame["month"], unit=" pp", audit=frame["symbol"])


def portfolio_diversification():
    prices = market_returns()
    pivot = int(.65 * len(prices))
    history, heldout = prices.iloc[:pivot], prices.iloc[pivot:]
    equal = np.repeat(1 / len(prices.columns), len(prices.columns))
    covariance = history.cov().to_numpy()
    opt = minimize(lambda w: float(w @ covariance @ w), equal, method="SLSQP",
                   bounds=[(0, .60)] * len(equal), constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                   options={"ftol": 1e-12})
    if not opt.success or not np.isclose(opt.x.sum(), 1):
        raise RuntimeError("The portfolio optimizer did not return valid weights.")
    weights = {"Equal weight": equal, "Minimum variance": opt.x}
    rows, drawdowns = [], []
    for name, weight in weights.items():
        returns = heldout.to_numpy() @ weight
        wealth = np.r_[1, np.cumprod(1 + returns)]
        drawdown = 100 * (wealth / np.maximum.accumulate(wealth) - 1)
        drawdowns.append((name, drawdown[1:]))
        rows.append((name, 100 * np.std(returns, ddof=1) * np.sqrt(12), float(drawdown.min()),
                     100 * (wealth[-1] - 1)))
    results = pd.DataFrame(rows, columns=["Allocation", "Annualized volatility (%)", "Worst drawdown (%)", "Total change (%)"])
    composition = pd.DataFrame({"Ticker": prices.columns, **weights})
    takeaway = (f"Across {len(heldout)} later months, equal-weight volatility was {rows[0][1]:.1f}% annualized "
                f"and the training-period minimum-variance mix was {rows[1][1]:.1f}%.")
    charts = {"Drawdown by month": chart(heldout.index.strftime("%b %y"), "Test month", "Decline from peak (%)",
                                       drawdowns, "%", kind="line", summary=takeaway)}
    return Outcome(takeaway, {"Holdout risk": results, "Frozen allocation weights": composition}, charts,
                   {"fit_months": len(history), "test_months": len(heldout)})


def inflation_and_real_rates():
    frame = csv("us-macrodata.csv", ("year", "quarter", "cpi", "tbilrate")).sort_values(["year", "quarter"])
    frame["inflation"] = 100 * (frame["cpi"] / frame["cpi"].shift(4) - 1)
    data = frame.dropna().copy()
    data["real proxy"] = data["tbilrate"] - data["inflation"]
    group = pd.cut(data["inflation"], [-np.inf, 2, 4, np.inf], labels=["Under 2%", "2–4%", "Over 4%"])
    rows = []
    for name, part in data.groupby(group, observed=True):
        rows.append((str(name), len(part), part["tbilrate"].mean(), part["real proxy"].mean(),
                     100 * (part["real proxy"] < 0).mean()))
    takeaway = f"In the highest inflation band, {rows[-1][-1]:.1f}% of quarters had a negative inflation-adjusted rate proxy."
    return comparison(rows, ["Inflation band", "Quarters", "Nominal mean (%)", "Real proxy mean (%)", "Negative proxy (%)"],
        x="Inflation band", y="Mean rate (%)", series=(("Nominal", "Nominal mean (%)"), ("Real proxy", "Real proxy mean (%)")),
        takeaway=takeaway, name="Rates by realized inflation regime", counts={"quarters": len(data)})


def baseball_run_differential():
    frame = csv("lahman-teams.csv", ("yearID", "teamID", "G", "W", "L", "R", "RA"))
    data = frame.loc[frame["yearID"].between(1980, 2022) & frame["lgID"].isin(["AL", "NL"]) & frame["G"].ge(100)].copy()
    actual = data["W"] / (data["W"] + data["L"])
    train = data["yearID"] < 2015
    test = ~train
    ratio = (data["RA"] / data["R"]).to_numpy()
    exponents = np.arange(1.4, 2.41, .05)
    best = min(exponents, key=lambda exp: np.abs(actual[train] - 1 / (1 + ratio[train] ** exp)).mean())
    estimates = {"League midpoint": np.full(len(data), .5), "Classic exponent 2": 1 / (1 + ratio ** 2),
                 "Fit exponent": 1 / (1 + ratio ** best)}
    rows = [(name, 100 * np.abs(actual[test] - predicted[test]).mean(),
             162 * np.abs(actual[test] - predicted[test]).mean()) for name, predicted in estimates.items()]
    detail = data.loc[test, ["yearID", "teamID", "R", "RA"]].copy()
    detail["Actual win %"] = 100 * actual[test]
    detail["Estimated win %"] = 100 * estimates["Fit exponent"][test]
    detail["Actual minus estimated (pp)"] = detail["Actual win %"] - detail["Estimated win %"]
    detail = detail.sort_values("Actual minus estimated (pp)", key=lambda col: col.abs(), ascending=False).head(12)
    takeaway = (f"The fitted exponent was {best:.2f}. On {int(test.sum())} later team-seasons its typical error "
                f"was {rows[-1][2]:.1f} wins per 162 games.")
    outcome = comparison(rows, ["Method", "MAE (pp)", "Wins per 162"], x="Method", y="Mean absolute win error",
        series=(("Wins per 162 games", "Wins per 162"),), takeaway=takeaway, name="Season reconstruction error",
        counts={"fit_team_seasons": int(train.sum()), "test_team_seasons": int(test.sum())})
    outcome.tables["Largest held-out gaps"] = detail
    return outcome


def pitcher_strikeout_forecast():
    raw = csv("lahman-pitching.csv", ("playerID", "yearID", "IPouts", "SO", "BB", "HR"))
    raw = raw.loc[raw["yearID"].between(1985, 2023) & raw["lgID"].isin(["AL", "NL"])]
    rollup = raw.groupby(["playerID", "yearID"], as_index=False)[["IPouts", "SO", "BB", "HR"]].sum()
    qualified = rollup.loc[rollup["IPouts"] >= 120].copy()
    for field in ("SO", "BB", "HR"):
        qualified[f"{field}_per_nine"] = 27 * qualified[field] / qualified["IPouts"]
    later = qualified[["playerID", "yearID", "SO_per_nine"]].rename(columns={"SO_per_nine": "next_strikeouts_per_nine"})
    later["yearID"] -= 1
    pairs = qualified.merge(later, on=["playerID", "yearID"], validate="one_to_one")
    return evaluate(pairs, "next_strikeouts_per_nine",
        numeric=("SO_per_nine", "BB_per_nine", "HR_per_nine", "IPouts"), order=pairs["yearID"], gap=1, unit=" K/9")


def baseball_aging_curves():
    raw = csv("lahman-batting.csv", ("playerID", "yearID", "AB", "H"), usecols=["playerID", "yearID", "AB", "H", "lgID"])
    major = raw.loc[raw["yearID"].between(1970, 2022) & raw["lgID"].isin(["AL", "NL"])]
    seasons = major.groupby(["playerID", "yearID"], as_index=False)[["AB", "H"]].sum()
    seasons = seasons.loc[seasons["AB"].ge(100)].copy()
    seasons["average"] = seasons["H"] / seasons["AB"]
    later = seasons[["playerID", "yearID", "average"]].rename(columns={"average": "next"})
    later["yearID"] -= 1
    paired = seasons.merge(later, on=["playerID", "yearID"], validate="one_to_one")
    people = csv("lahman-people.csv", ("playerID", "birthYear"), usecols=["playerID", "birthYear"])
    data = paired.merge(people, on="playerID", validate="many_to_one")
    data["Age"] = data["yearID"] - data["birthYear"]
    data["Delta"] = 1000 * (data["next"] - data["average"])
    rng = np.random.default_rng(42)
    out = []
    for age, part in data.loc[data["Age"].between(22, 38)].groupby("Age"):
        values = part["Delta"].to_numpy()
        means = rng.choice(values, (700, len(values)), replace=True).mean(axis=1)
        low, high = np.quantile(means, [.025, .975])
        out.append((int(age), len(values), values.mean(), low, high))
    early = next(row for row in out if row[0] == 24)[2]
    late = next(row for row in out if row[0] == 35)[2]
    takeaway = f"The average next-season change was {early:+.1f} batting points at age 24 and {late:+.1f} at 35."
    return comparison(out, ["Age", "Season pairs", "Change", "95% low", "95% high"], x="Age", y="Batting-average points",
        series=(("Mean change", "Change"), ("95% low", "95% low"), ("95% high", "95% high")),
        takeaway=takeaway, name="Paired-season age curve", counts={"season_pairs": sum(row[1] for row in out)}, kind="line")


@lru_cache
def football_matches():
    columns = ["date", "division", "home_team", "away_team", "home_score", "away_score"]
    data = json_rows("football-results.json", columns)[columns].copy()
    data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
    data = data.dropna().drop_duplicates().sort_values("date")
    if len(data) < 1000 or data[["home_score", "away_score"]].lt(0).any().any():
        raise ValueError("Expected a historical match panel with nonnegative goals.")
    data["goal_gap"] = data["home_score"] - data["away_score"]
    data["score"] = np.select([data["goal_gap"] > 0, data["goal_gap"] < 0], [1., 0.], default=.5)
    return data


def football_home_advantage():
    frame = football_matches()
    rng = np.random.default_rng(42)
    out = []
    for name, part in frame.groupby("division"):
        margins = part["goal_gap"].to_numpy()
        win = 100 * (margins > 0).mean()
        draws = rng.choice(margins, (700, len(margins)), replace=True)
        low, high = np.quantile((draws > 0).mean(axis=1) * 100, [.025, .975])
        out.append((name, len(part), win, 100 * (margins == 0).mean(), margins.mean(), low, high))
    best = max(out, key=lambda row: row[2])
    takeaway = f"Home win share ranged from {min(row[2] for row in out):.1f}% to {best[2]:.1f}% across the recorded leagues."
    return comparison(out, ["League", "Matches", "Home wins (%)", "Draws (%)", "Home goals minus away", "95% low", "95% high"],
        x="League", y="Home wins (%)", series=(("Home wins", "Home wins (%)"),), counts={"matches": len(frame)},
        takeaway=takeaway, name="Home advantage by league", bounds=[0, 70])


def football_elo_predictions():
    frame = football_matches()
    cutoff = "2016-07-01"

    def replay(k):
        from collections import defaultdict
        ratings = defaultdict(lambda: 1500.)
        rows = []
        for date, day in frame.groupby("date", sort=True):
            changes = defaultdict(float)
            for match in day.itertuples():
                home, away = (match.division, match.home_team), (match.division, match.away_team)
                predicted = 1 / (1 + 10 ** ((ratings[away] - ratings[home] - 60) / 400))
                movement = k * (match.score - predicted)
                changes[home] += movement
                changes[away] -= movement
                rows.append((date, match.division, match.score, predicted))
            for team, change in changes.items():
                ratings[team] += change
        return pd.DataFrame(rows, columns=["Date", "League", "Score", "Prediction"])

    tuning = []
    for k in (10, 20, 40):
        trial = replay(k)
        train = trial.loc[trial["Date"].between("2014-07-01", cutoff, inclusive="left")]
        tuning.append((k, float(((train["Score"] - train["Prediction"]) ** 2).mean())))
    best = min(tuning, key=lambda row: row[1])[0]
    replayed = replay(best)
    baseline = replayed.loc[replayed["Date"].lt(cutoff)].groupby("League")["Score"].mean()
    testing = replayed.loc[replayed["Date"].ge(cutoff)].copy()
    testing["Home prior"] = testing["League"].map(baseline)
    if testing["Home prior"].isna().any():
        raise ValueError("The league prior needs earlier matches for each test league.")
    out = []
    for name, part in testing.groupby("League"):
        out.append((name, len(part), ((part["Score"] - part["Prediction"]) ** 2).mean(),
                    ((part["Score"] - part["Home prior"]) ** 2).mean()))
    takeaway = (f"The earlier matches selected K={best}. On {len(testing):,} later fixtures, "
                f"the rating's mean squared score error was {((testing['Score'] - testing['Prediction'])**2).mean():.3f}.")
    outcome = comparison(out, ["League", "Test matches", "Elo", "League prior"], x="League", y="Mean squared score error",
        series=(("Elo", "Elo"), ("League prior", "League prior")), takeaway=takeaway, name="Sequential test replay",
        counts={"earlier_matches": len(frame) - len(testing), "test_matches": len(testing)})
    outcome.tables["Earlier tuning scores"] = pd.DataFrame(tuning, columns=["K", "MSE"])
    return outcome
