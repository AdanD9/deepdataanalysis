"""Export aggregate values used in the interactive companion plots."""

import numpy as np

from . import bank, bikes, breast, causal, network, retail


def values(sequence):
    return [round(float(value), 5) for value in sequence]


def chart(x, label, y_label, series, unit="", kind="bars", bounds=None):
    return {
        "x": list(x), "xLabel": label, "yLabel": y_label,
        "series": [{"name": name, "values": values(points)} for name, points in series],
        "unit": unit, "kind": kind, "bounds": bounds,
    }


def breast_data():
    rates, cross_validation, auc = breast.analyze()
    return {"rates": rates, "cv": cross_validation, "auc": auc}


def bike_data():
    _, _, diagnostics, *_ = bikes.analyze()
    groups = ["All hours", "Dry", "Precipitation", "Weekday rush", "Other hours"]
    names = ["Raw quantiles", "Fixed-width split", "Calibrated quantiles"]
    charts = {}
    for key, field, unit, label, bounds in [
        ("coverage", "Coverage (%)", "%", "Observed coverage (%)", [0, 100]),
        ("width", "Width", "", "Mean width (rentals)", None),
        ("score", "Interval score", "", "Mean interval score", None),
    ]:
        pivot = diagnostics.pivot(index="Subset", columns="Interval", values=field).loc[groups]
        series = [(name, pivot[name]) for name in names]
        if key == "coverage":
            series.append(("90% target", [90] * len(groups)))
        charts[key] = chart(["All", "Dry", "Wet", "Rush", "Other"], "Operating-hour group",
                            label, series, unit=unit, bounds=bounds)
        if key == "coverage":
            charts[key]["series"][-1]["style"] = "reference"
            fixed = pivot.loc["Weekday rush", "Fixed-width split"]
            charts[key]["summary"] = f"The fixed-radius band covered {fixed:.1f}% of weekday rush hours."
        elif key == "width":
            wet = pivot.loc["Precipitation"]
            short = wet["Fixed-width split"] - wet["Calibrated quantiles"]
            charts[key]["summary"] = f"In rain or snow, calibrated quantiles saved {short:.0f} rentals of average width versus the fixed-radius band."
        else:
            best = pivot.loc["All hours"].idxmin()
            charts[key]["summary"] = f"{best} scored best across all operating hours. Lower is better."
    return charts


def bank_data():
    _, _, outcomes, probabilities, _ = bank.analyze()
    take = np.ceil(np.arange(101) / 100 * len(outcomes)).astype(int)
    runs = {}
    labels = {
        "logistic": "Pre-call logistic", "boosting": "Pre-call boosting", "post": "Duration ablation (leakage)",
    }
    for key, label in labels.items():
        rank = np.argsort(-probabilities[label], kind="stable")
        cumulative = np.r_[0, np.cumsum(outcomes[rank])]
        runs[key] = cumulative[take].tolist()
    return {"selected": take.tolist(), "subscribers": int(outcomes.sum()), "captured": runs}


def retail_data():
    _, segments, recency, rankings, *_ = retail.analyze()
    output = {
        "segments": chart(["Lower spend", "Higher spend"], "Segment", "Purchased again (%)",
                          [("Repeat purchase", segments["Repeat (%)"])], "%", bounds=[0, 100]),
        "recency": chart(["Newest", "Second", "Third", "Oldest"], "Recency quartile", "Purchased again (%)",
                         [("Repeat purchase", recency["Repeat (%)"])], "%", bounds=[0, 100]),
        "ranking": chart(["Random", "Segment", "Recency", "Invoices"], "Ranking used", "Score",
                         [(name, rankings[name]) for name in ("Average precision", "ROC AUC")], bounds=[0, 1]),
    }
    gap = segments["Repeat (%)"].iloc[1] - segments["Repeat (%)"].iloc[0]
    output["segments"]["summary"] = f"The higher-spend segment returned {gap:.1f} percentage points more often."
    output["recency"]["summary"] = "The customers who had bought most recently returned most frequently."
    output["ranking"]["summary"] = "Invoice count ranked individual customers better than either recency or segment membership."
    return output


def network_data():
    communities, links, *_ = network.analyze()
    output = {
        "groups": chart([f"{value:g}" for value in communities["Resolution"]], "Louvain resolution", "Adjusted mutual information",
                        [(name, communities[name]) for name in ("Department AMI", "Permuted-label AMI")], kind="line"),
    }
    output["groups"]["summary"] = "Finer communities matched departments more closely. Shuffled labels stayed near zero."
    for key, label in (("uniform", "Uniform nonedges"), ("hard", "Two-hop nonedges")):
        part = links[links["Negatives"].eq(label)]
        output[key] = chart(["Neighbors", "Jaccard", "Adamic–Adar", "Degree"], "Pair score", "Mean score over six splits",
                            [(name, part[name]) for name in ("Mean AP", "Mean ROC AUC")], bounds=[0, 1])
        average_precision = part.loc[part["Method"].eq("Adamic–Adar"), "Mean AP"].iloc[0]
        output[key]["summary"] = f"Adamic–Adar led this comparison with average precision of {average_precision:.3f}."
    return output


def causal_data():
    estimates, sensitivity, *_ = causal.analyze()
    x = [f"{value:.2f}" for value in sensitivity["Propensity cap"]]
    trial = estimates.loc[estimates["Estimator"].eq("Randomized benchmark"), "Contrast ($)"].iloc[0]
    output = {
        "earnings": chart(x, "Propensity cap", "Earnings contrast ($)", [
            ("Survey estimate", sensitivity["Adjusted contrast ($)"]), ("Randomized benchmark", [trial] * len(x)),
        ], "$", kind="line"),
        "effective": chart(x, "Propensity cap", "Equivalent controls",
                           [("Effective sample size", sensitivity["Effective control n"])], kind="line"),
        "balance": chart(x, "Propensity cap", "Absolute standardized mean difference",
                         [("Largest difference", sensitivity["Largest absolute SMD"])], kind="line"),
    }
    output["earnings"]["summary"] = "The survey estimates sit below the randomized benchmark at all four caps."
    output["effective"]["summary"] = "The 0.50 cap spreads the weights out the most, increasing the effective control count."
    output["balance"]["summary"] = "The least concentrated weights also leave the largest difference in recorded characteristics."
    return output


def build():
    return {
        "breast": breast_data(), "bike": bike_data(), "bank": bank_data(),
        "retail": retail_data(), "network": network_data(), "causal": causal_data(),
    }
