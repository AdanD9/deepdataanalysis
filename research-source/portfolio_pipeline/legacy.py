"""Run the existing research through the same file and chart contracts."""

import numpy as np
import pandas as pd

from additional_projects import CASES
from studies import bank, bikes, breast, causal, network, retail
from studies.lab_output import chart
from .evaluation import Outcome


ORIGINAL_CASES = {case["slug"]: case for case in CASES}


def run(slug):
    if slug in ORIGINAL_CASES:
        record = ORIGINAL_CASES[slug]
        study = record["run"]()
        views = {label: study["plots"][key] for key, label in record["select"]}
        return Outcome(study["takeaway"], dict(study["tables"]), views)
    return SPECIAL[slug]()


def breast_cancer():
    rates, validation, auc = breast.analyze()
    baseline, baseline_auc = breast.logistic_baseline()
    rows = []
    for name, counts, model_auc in (("Logistic regression", baseline, baseline_auc), ("Neural network", rates[50], auc)):
        tn, fp, fn, tp = counts
        rows.append((name, tp + tn, tp, fn, fp, tn, model_auc))
    outcomes = pd.DataFrame(rows, columns=["Model", "Correct", "Detected malignant", "Missed malignant", "False alerts",
                                          "Correct benign", "ROC AUC"])
    thresholds = np.arange(101)
    confusion = np.asarray(rates)
    sensitivity = 100 * confusion[:, 3] / (confusion[:, 2] + confusion[:, 3])
    specificity = 100 * confusion[:, 0] / (confusion[:, 0] + confusion[:, 1])
    threshold_data = pd.DataFrame({"Threshold (%)": thresholds, "Malignant recall (%)": sensitivity,
                                   "Benign specificity (%)": specificity})
    takeaway = (f"At the 0.50 cutoff the neural network found {rates[50][3]} of 42 malignant cases, "
                f"and averaged {100 * validation:.1f}% accuracy in training cross-validation.")
    view = chart([f"{value}%" for value in thresholds], "Score threshold", "Rate (%)",
                 [("Malignant recall", sensitivity), ("Benign specificity", specificity)],
                 "%", kind="line", bounds=[0, 100], summary=takeaway)
    return Outcome(takeaway, {"Shared holdout comparison": outcomes, "Threshold curves": threshold_data},
                   {"Threshold curves": view}, {"fit_rows": 455, "test_rows": 114})


def bank_marketing():
    periods, metrics, outcomes, scores, _ = bank.analyze()
    calls = []
    for name in ("Pre-call logistic", "Pre-call boosting"):
        ranking = np.argsort(-scores[name], kind="stable")
        for fraction in (.05, .10, .20, .35, .50, .75, 1.):
            offered = int(np.ceil(len(outcomes) * fraction))
            hits = int(outcomes[ranking[:offered]].sum())
            calls.append((name, int(100 * fraction), offered, hits, 100 * hits / offered, 100 * hits / outcomes.sum()))
    budgets = pd.DataFrame(calls, columns=["Ranking", "Contact budget (%)", "Calls", "Subscriptions",
                                           "Precision (%)", "Captured (%)"])
    uptake = budgets.pivot(index="Contact budget (%)", columns="Ranking", values="Captured (%)")
    boosting = metrics.loc[metrics["Model"].eq("Pre-call boosting")].iloc[0]
    takeaway = (f"On {len(outcomes):,} later contacts, pre-call boosting had average precision "
                f"{boosting['Average precision']:.3f} and Brier score {boosting['Brier']:.3f}.")
    views = {"Subscribers captured": chart([f"{value}%" for value in uptake.index], "Contact budget",
        "Subscribers captured (%)", [(name, uptake[name]) for name in uptake], "%", bounds=[0, 100], summary=takeaway)}
    return Outcome(takeaway, {"Fit, calibration and test periods": periods, "Held-out metrics": metrics,
        "Capture at fixed budgets": budgets}, views, {"test_contacts": len(outcomes)})


def bike_demand():
    periods, point, diagnostics, test, _, intervals = bikes.analyze()
    actual = test["rentals"].to_numpy()
    directional = []
    for label, mask in (("All hours", np.ones(len(test), dtype=bool)), ("Weekday rush", test["rush"].to_numpy())):
        for name, (lower, upper) in intervals.items():
            directional.append((label, name, 100 * (actual[mask] < lower[mask]).mean(), 100 * (actual[mask] > upper[mask]).mean()))
    direction = pd.DataFrame(directional, columns=["Subset", "Band", "Below lower (%)", "Above upper (%)"])
    coverage = diagnostics.pivot(index="Subset", columns="Interval", values="Coverage (%)")
    rush = coverage.loc["Weekday rush", "Fixed-width split"]
    takeaway = f"The fixed-width band covered {rush:.1f}% of rush-hour evaluation counts against a 90% nominal target."
    views = {"Interval coverage": chart(coverage.index, "Operating hour group", "Coverage (%)",
                [(column, coverage[column]) for column in coverage], "%", bounds=[0, 100], summary=takeaway)}
    return Outcome(takeaway, {"Time windows": periods, "Point forecast metrics": point, "Interval diagnostics": diagnostics,
                            "Directional interval misses": direction}, views, {"test_hours": len(test)})


def retail_segments():
    candidates, segments, recency, rankings, profiles, *_ = retail.analyze()
    activity = profiles.groupby("Segment", as_index=False).agg(Customers=("Repeat", "size"), Buyers=("Repeat", "sum"),
                        **{"Follow-up gross": ("Future gross", "sum")})
    for name in ("Customers", "Buyers", "Follow-up gross"):
        activity[f"{name} share (%)"] = 100 * activity[name] / activity[name].sum()
    highest = rankings.loc[rankings["Average precision"].idxmax()]
    takeaway = f"{highest['Ranking']} ranked first by average precision ({highest['Average precision']:.3f}) on later repeat purchases."
    plot = chart(["Random", "Segment", "Recency", "Invoice count"], "Ranking rule", "Held-out average precision",
                 [("Average precision", rankings["Average precision"])], bounds=[0, 1], summary=takeaway)
    return Outcome(takeaway, {"Candidate cluster counts": candidates, "Segment profiles and outcomes": segments,
        "Recency comparison": recency, "Ranking metrics": rankings, "Follow-up activity by segment": activity},
        {"Ranking performance": plot}, {"customer_profiles": len(profiles)})


def email_network():
    communities, links, _, graph = network.analyze()
    harder = links.loc[links["Negatives"].eq("Two-hop nonedges")]
    top = harder.loc[harder["Mean AP"].idxmax()]
    takeaway = f"{top['Method']} led the two-hop comparison with mean average precision of {top['Mean AP']:.3f}."
    views = {"Two-hop link recovery": chart(harder["Method"], "Score", "Mean ranking metric",
        [("Average precision", harder["Mean AP"]), ("ROC AUC", harder["Mean ROC AUC"])], bounds=[0, 1], summary=takeaway)}
    return Outcome(takeaway, {"Community agreement": communities, "Link ranking evaluations": links}, views,
                   {"network_nodes": graph["nodes"], "network_edges": graph["edges"]})


def job_training():
    estimates, sensitivity, balance, _, treatment = causal.analyze()
    takeaway = (f"The randomized comparison was {estimates.iloc[0, 1]:,.0f} dollars, "
                f"and the unadjusted survey comparison was {estimates.iloc[1, 1]:,.0f} dollars.")
    plot = chart(estimates["Estimator"], "Comparison", "Earnings contrast (dollars)",
                 [("Estimate", estimates["Contrast ($)"])], summary=takeaway)
    return Outcome(takeaway, {"Earnings contrasts": estimates, "Weight cap sensitivity": sensitivity, "Covariate balance": balance},
                   {"Earnings contrasts": plot}, {"treated": int(treatment.sum()), "survey_controls": int((~treatment).sum()),
                                                  "randomized_controls": 260})


SPECIAL = {"breast-cancer-classification": breast_cancer, "bank-marketing-drift": bank_marketing,
           "bike-demand-intervals": bike_demand, "retail-segments": retail_segments,
           "email-network": email_network, "job-training-effects": job_training}
