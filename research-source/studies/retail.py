from io import BytesIO
from zipfile import ZipFile

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from .shared import BLUE, GREEN, ORANGE, chart_style, dataset

CUTOFF = pd.Timestamp("2011-09-01")
END = CUTOFF + pd.Timedelta(days=90)
FEATURES = ["Recency", "Invoices", "Spend"]


def customers():
    with ZipFile(dataset("online-retail.zip")) as archive:
        sheet = BytesIO(archive.read("Online Retail.xlsx"))
    columns = ["InvoiceNo", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"]
    lines = pd.read_excel(sheet, engine="openpyxl", usecols=columns, dtype={"InvoiceNo": str})
    assert len(lines) == 541909
    keep = (lines["CustomerID"].notna() & lines["InvoiceDate"].notna()
            & lines["Quantity"].gt(0) & lines["UnitPrice"].gt(0)
            & ~lines["InvoiceNo"].str.startswith("C", na=False))
    purchases = lines.loc[keep].copy()
    purchases["gross"] = purchases["Quantity"] * purchases["UnitPrice"]
    history = purchases[purchases["InvoiceDate"] < CUTOFF]
    followup = purchases[purchases["InvoiceDate"].ge(CUTOFF) & purchases["InvoiceDate"].lt(END)]
    profile = history.groupby("CustomerID").agg(
        Latest=("InvoiceDate", "max"), Invoices=("InvoiceNo", "nunique"), Spend=("gross", "sum"))
    profile["Recency"] = (CUTOFF - profile["Latest"].dt.normalize()).dt.days
    profile["Repeat"] = profile.index.isin(followup["CustomerID"])
    future_spend = followup.groupby("CustomerID")["gross"].sum()
    profile["Future gross"] = future_spend.reindex(profile.index).fillna(0)
    return profile, len(purchases), len(lines)


def fit_model(features, clusters, seed):
    model = make_pipeline(RobustScaler(), KMeans(n_clusters=clusters, n_init=20, random_state=seed))
    return model.fit(features)


def wilson(proportion, count, z=1.96):
    center = (proportion + z * z / (2 * count)) / (1 + z * z / count)
    spread = z * np.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return center - spread, center + spread


def analyze():
    profile, kept, total = customers()
    features = np.log1p(profile[FEATURES].to_numpy())
    generator = np.random.default_rng(630)
    subsamples = [generator.choice(len(profile), int(0.75 * len(profile)), replace=False) for _ in range(10)]
    diagnostics, labels = [], {}
    with threadpool_limits(limits=2):
        for clusters in range(2, 7):
            model = fit_model(features, clusters, 42)
            labels[clusters] = assignment = model.predict(features)
            stability = [
                adjusted_rand_score(assignment, fit_model(features[subset], clusters, 100 + i).predict(features))
                for i, subset in enumerate(subsamples)
            ]
            silhouette = silhouette_score(model[0].transform(features), assignment, sample_size=1800, random_state=42)
            diagnostics.append({"Clusters": clusters, "Silhouette": silhouette, "Median ARI": np.median(stability),
                                "Minimum ARI": min(stability)})
    comparison = pd.DataFrame(diagnostics)
    best = int(comparison.loc[comparison["Silhouette"].idxmax(), "Clusters"])
    profile["Raw group"] = labels[best]
    order = profile.groupby("Raw group")["Spend"].median().sort_values().index
    profile["Segment"] = profile["Raw group"].map({key: i + 1 for i, key in enumerate(order)})
    summary = profile.groupby("Segment", as_index=False).agg(
        Customers=("Repeat", "size"), **{"Median recency (days)": ("Recency", "median"),
        "Median invoices": ("Invoices", "median"), "Median gross (£)": ("Spend", "median"),
        "Repeat fraction": ("Repeat", "mean"), "Mean future gross (£)": ("Future gross", "mean")}
    )
    lows, highs = wilson(summary["Repeat fraction"], summary["Customers"])
    summary["Repeat (%)"] = summary.pop("Repeat fraction") * 100
    summary["95% low"] = lows * 100
    summary["95% high"] = highs * 100
    profile["Recency band"] = pd.qcut(profile["Recency"], 4, duplicates="drop")
    baseline = profile.groupby("Recency band", observed=True)["Repeat"].agg(["size", "mean"]).reset_index()
    baseline["Repeat (%)"] = 100 * baseline.pop("mean")
    baseline = baseline.rename(columns={"size": "Customers"})
    rankings = pd.DataFrame([
        {"Ranking": name, "Average precision": average_precision_score(profile["Repeat"], score),
         "ROC AUC": roc_auc_score(profile["Repeat"], score)}
        for name, score in (("Random ranking", np.ones(len(profile))), ("Segment by historical spend", profile["Segment"]),
                            ("More recent purchase", -profile["Recency"]), ("More historical invoices", profile["Invoices"]))
    ])
    return comparison, summary, baseline, rankings, profile, best, kept, total


def plot_repeat(summary, overall):
    chart_style()
    rate = summary["Repeat (%)"]
    errors = np.vstack([rate - summary["95% low"], summary["95% high"] - rate])
    figure, axis = plt.subplots(figsize=(7.3, 3.5), layout="constrained")
    y = [f"Segment {x}" for x in summary["Segment"]]
    axis.errorbar(rate, y, xerr=errors, fmt="o", color=BLUE, capsize=4, label="95% Wilson interval")
    axis.axvline(overall * 100, color=ORANGE, linestyle="--", label="All prior customers")
    axis.set(xlabel="Made a purchase in the next 90 days (%)", xlim=(0, 100))
    axis.grid(axis="x")
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    return figure


def plot_profiles(profile):
    chart_style()
    palette = [BLUE, ORANGE, GREEN, "#71527f", "#555c64", "#625719"]
    figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for (segment, part), color in zip(profile.groupby("Segment"), palette):
        axis.scatter(part["Recency"], part["Spend"], s=9, alpha=0.42, color=color, label=f"Segment {segment}", rasterized=True)
    axis.set(xlabel="Days since last purchase at cutoff", ylabel="Historical gross spend (£)", yscale="log")
    axis.grid(axis="y")
    axis.legend(ncols=2, fontsize=8)
    return figure
