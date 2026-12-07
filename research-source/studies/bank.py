from io import BytesIO
from zipfile import ZipFile

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .shared import BLUE, GREEN, ORANGE, chart_style, dataset


def load():
    with ZipFile(dataset("bank.zip")) as bundle:
        nested = BytesIO(bundle.read("bank-additional.zip"))
    with ZipFile(nested) as archive, archive.open("bank-additional/bank-additional-full.csv") as stream:
        frame = pd.read_csv(stream, sep=";")
    assert len(frame) == 41188
    frame["previously_contacted"] = frame["pdays"].ne(999).astype(int)
    frame["pdays"] = frame["pdays"].replace(999, -1)
    frame["campaign"] = frame["campaign"] - 1
    return frame


def make_model(algorithm):
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), make_column_selector(dtype_include=np.number)),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(transform, algorithm)


def boosted():
    return HistGradientBoostingClassifier(max_iter=160, min_samples_leaf=45, max_leaf_nodes=15,
                                          l2_regularization=3, early_stopping=False, random_state=42)


def logit(probabilities):
    p = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def analyze():
    data = load()
    y = data.pop("y").eq("yes").to_numpy().astype(int)
    early, middle = (int(fraction * len(data)) for fraction in (0.55, 0.75))
    splits = [("Fit", slice(0, early)), ("Calibrate", slice(early, middle)), ("Evaluate", slice(middle, None))]
    split_table = pd.DataFrame([
        {"Split": label, "Records": len(y[part]), "Yes (%)": 100 * y[part].mean()}
        for label, part in splits
    ])
    pre = data.drop(columns="duration")
    test_y = y[middle:]
    predictions = {"Training base rate": np.full(len(test_y), y[:early].mean())}

    with threadpool_limits(limits=2):
        comparisons = [
            ("Pre-call logistic", pre, LogisticRegression(max_iter=1000)),
            ("Pre-call boosting", pre, boosted()),
            ("Duration ablation (leakage)", data, boosted()),
        ]
        for name, features, algorithm in comparisons:
            model = make_model(algorithm).fit(features.iloc[:early], y[:early])
            predictions[name] = model.predict_proba(features.iloc[middle:])[:, 1]
            if name == "Pre-call boosting":
                raw = model.predict_proba(features.iloc[early:middle])[:, 1]
                calibration_logits = logit(raw).ravel()
                calibration_y = y[early:middle]
                offset = brentq(lambda delta: expit(calibration_logits + delta).mean() - calibration_y.mean(), -40, 40)
                predictions["Pre-call intercept update"] = expit(logit(predictions[name]).ravel() + offset)
                audit = LogisticRegression(C=10).fit(logit(raw), calibration_y)
                slope = audit.coef_[0, 0]

    budget = int(np.ceil(0.20 * len(test_y)))
    metrics = []
    for name, score in predictions.items():
        selected = np.argsort(-score, kind="stable")[:budget]
        metrics.append({"Model": name, "Average precision": average_precision_score(test_y, score),
                        "ROC AUC": roc_auc_score(test_y, score), "Brier": brier_score_loss(test_y, score),
                        "Log loss": log_loss(test_y, score),
                        "Top 20% precision (%)": 100 * (test_y[selected].mean() if np.ptp(score) else test_y.mean()),
                        "Average score (%)": 100 * score.mean()})
    return split_table, pd.DataFrame(metrics), test_y, predictions, slope


def plot_calibration(y, predictions):
    chart_style()
    figure, axis = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#526174", label="Perfect calibration")
    for name, color, marker in (("Pre-call logistic", GREEN, "s"), ("Pre-call boosting", ORANGE, "o"),
                                ("Pre-call intercept update", BLUE, "D")):
        fraction, score = calibration_curve(y, predictions[name], n_bins=10, strategy="quantile")
        axis.plot(score, fraction, color=color, marker=marker, label=name)
    axis.set(xlabel="Mean predicted probability", ylabel="Observed subscription fraction", xlim=(0, 1), ylim=(0, 1))
    axis.grid()
    axis.legend(loc="lower right", fontsize=8)
    return figure


def plot_capture(y, predictions):
    chart_style()
    figure, axis = plt.subplots(figsize=(6.6, 4.2), layout="constrained")
    share = np.arange(1, len(y) + 1) / len(y)
    axis.plot([0, 1], [0, 1], color="#526174", ls="--", label="Random ranking")
    for name, color in (("Pre-call logistic", GREEN), ("Pre-call boosting", BLUE),
                        ("Duration ablation (leakage)", ORANGE)):
        order = np.argsort(-predictions[name], kind="stable")
        axis.plot(share, np.cumsum(y[order]) / y.sum(), color=color, label=name)
    axis.axvline(0.20, color="#526174", lw=1, alpha=0.6)
    axis.set(xlabel="Fraction of test records contacted", ylabel="Fraction of subscribers captured", xlim=(0, 1), ylim=(0, 1))
    axis.grid()
    axis.legend(loc="lower right", fontsize=8)
    return figure
