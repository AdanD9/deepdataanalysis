"""Common evaluation contracts for the supervised studies."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, mean_absolute_error,
    roc_auc_score, root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from studies.lab_output import chart
from studies.shared import dataset


@dataclass
class Outcome:
    takeaway: str
    tables: dict
    charts: dict
    counts: dict | None = None
    estimator: object | None = None
    schema: dict | None = None
    example: dict | None = None


def csv(name, required=(), **kwargs):
    frame = pd.read_csv(dataset(name), **kwargs)
    check_columns(frame, required)
    return frame


def json_rows(name, required=()):
    frame = pd.read_json(dataset(name))
    check_columns(frame, required)
    return frame


def check_columns(frame, required):
    missing = set(required) - set(frame.columns)
    if frame.empty or missing:
        raise ValueError(f"Expected a populated table and columns {', '.join(sorted(missing))}.")


def holdout(y, binary, order=None, groups=None, fraction=.25, gap=0):
    indices = np.arange(len(y))
    if order is not None:
        values = pd.Series(order)
        if values.isna().any():
            raise ValueError("Time-split labels must be present.")
        unique = values.drop_duplicates().sort_values()
        split_index = max(gap + 1, int(len(unique) * (1 - fraction)))
        cutoff = unique.iloc[split_index]
        return indices[values.lt(unique.iloc[split_index - gap])], indices[values.ge(cutoff)], f"Time holdout from {cutoff}"
    if groups is not None:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
                           .split(indices, y, groups))
        assert not set(np.asarray(groups)[train]).intersection(np.asarray(groups)[test])
        return train, test, "Seeded group holdout"
    train, test = train_test_split(indices, test_size=fraction, random_state=42, stratify=y if binary else None)
    return train, test, "Seeded row holdout (42)"


def preprocessing(numeric, categorical):
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def evaluate(frame, target, *, numeric, categorical=(), binary=False, order=None, groups=None, poisson=False,
             gap=0, audit=None, unit=""):
    columns = list(numeric) + list(categorical)
    check_columns(frame, [*columns, target])
    features = frame[columns].copy()
    for name in categorical:
        values = features[name].astype(object)
        features[name] = values.where(values.notna(), np.nan)
    y = frame[target].to_numpy(dtype=float)
    if len(y) < 30 or not np.isfinite(y).all() or (binary and set(y) != {0, 1}):
        raise ValueError("The outcome must be finite and match the declared task.")
    train, test, split = holdout(y, binary, order=order, groups=groups, gap=gap)
    if len(train) < 20 or len(test) < 8 or (binary and (len(set(y[train])) != 2 or len(set(y[test])) != 2)):
        raise ValueError("The fixed split needs enough rows and both outcome classes.")
    if binary:
        algorithms = {"Prevalence": DummyClassifier(strategy="prior"), "Logistic": LogisticRegression(max_iter=1000),
                      "Boosted trees": HistGradientBoostingClassifier(max_iter=140, min_samples_leaf=12,
                                                                     early_stopping=False, random_state=42)}
        release_name = "Logistic"
    else:
        loss = "poisson" if poisson else "squared_error"
        algorithms = {"Training median": DummyRegressor(strategy="median"),
                      "Poisson" if poisson else "Ridge": PoissonRegressor(alpha=.1) if poisson else Ridge(alpha=3),
                      "Boosted trees": HistGradientBoostingRegressor(loss=loss, max_iter=140, min_samples_leaf=12,
                                                                    early_stopping=False, random_state=42)}
        release_name = "Poisson" if poisson else "Ridge"
    observed = y[test]
    predictions = {}
    rows = []
    with threadpool_limits(limits=2):
        for name, algorithm in algorithms.items():
            model = make_pipeline(preprocessing(list(numeric), list(categorical)), algorithm)
            model.fit(features.iloc[train], y[train])
            if name == release_name:
                estimator = model
            if binary:
                probability = model.predict_proba(features.iloc[test])[:, 1]
                predictions[name] = probability
                rows.append((name, roc_auc_score(observed, probability), average_precision_score(observed, probability),
                             brier_score_loss(observed, probability), log_loss(observed, probability)))
            else:
                prediction = model.predict(features.iloc[test])
                predictions[name] = prediction
                rows.append((name, mean_absolute_error(observed, prediction), root_mean_squared_error(observed, prediction),
                             np.mean(prediction - observed)))
    released = predictions[release_name]
    if binary:
        table = pd.DataFrame(rows, columns=["Model", "ROC AUC", "Average precision", "Brier", "Log loss"])
        metric = "Brier"
        band = pd.cut(released, [-.001, .2, .4, .6, .8, 1], labels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"])
        calibration = pd.DataFrame({"Score band": band, "Observed": observed, "Predicted": released})
        diagnostic = calibration.groupby("Score band", observed=True, as_index=False).agg(
            Rows=("Observed", "size"), **{"Observed (%)": ("Observed", lambda s: s.mean() * 100),
                                          "Predicted (%)": ("Predicted", lambda s: s.mean() * 100)})
        second = chart(diagnostic["Score band"].astype(str), "Released model score band", "Positive cases (%)",
                       [(name, diagnostic[name]) for name in ("Predicted (%)", "Observed (%)")], "%", bounds=[0, 100])
        diagnostics_name = "Calibration of released logistic model"
    else:
        table = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "Mean signed error"])
        metric = "MAE"
        band = pd.qcut(observed, 4, labels=False, duplicates="drop")
        residuals = pd.DataFrame({"Observed band": band, "Observed": observed, "Prediction": released,
                                  "Absolute error": np.abs(released - observed)})
        diagnostic = residuals.groupby("Observed band", as_index=False).agg(
            Rows=("Observed", "size"), **{"Mean observed": ("Observed", "mean"), "Mean prediction": ("Prediction", "mean"),
                                          "MAE": ("Absolute error", "mean")})
        diagnostic["Observed band"] = diagnostic["Observed band"].map(lambda value: f"Group {int(value) + 1}")
        second = chart(diagnostic["Observed band"], "Test outcomes from low to high", "Mean outcome",
                       [(name, diagnostic[name]) for name in ("Mean observed", "Mean prediction")])
        diagnostics_name = "Released model errors by test outcome band"
    best = table.loc[table[metric].idxmin()]
    takeaway = f"{split} used {len(test):,} held-out rows. {best['Model']} gave the lowest {metric} ({best[metric]:.3f}{unit})."
    if best.name != 0:
        takeaway += f" The baseline scored {table.iloc[0][metric]:.3f}{unit}."
    else:
        takeaway += f" The released {release_name.lower()} model scored {table.iloc[1][metric]:.3f}{unit}."
    charts = {
        "Held-out comparison": chart(table["Model"], "Model", metric, [(metric, table[metric])], summary=takeaway),
        diagnostics_name: second,
    }
    tables = {"Holdout model comparison": table, diagnostics_name: diagnostic}
    if audit is not None:
        audit_values = pd.Series(audit).reset_index(drop=True).iloc[test].to_numpy()
        error = (released - observed) ** 2 if binary else np.abs(released - observed)
        label = "Brier" if binary else "MAE"
        grouped = pd.DataFrame({"Group": audit_values, "Error": error}).groupby("Group", observed=True)
        breakdown = grouped["Error"].agg(["size", "mean"]).reset_index().rename(columns={"size": "Rows", "mean": label})
        tables["Released model performance by audit group"] = breakdown
    schema = {"model": release_name, "task": "probability" if binary else "regression",
              "fields": [{"name": name, "type": "number" if name in numeric else "text"} for name in columns]}
    training = features.iloc[train]
    example = {name: float(training[name].median()) for name in numeric}
    example.update({name: str(training[name].mode().iloc[0]) for name in categorical})
    return Outcome(takeaway, tables, charts, {"fit_rows": len(train), "test_rows": len(test)},
                   estimator, schema, example)


def comparison(rows, columns, *, x, y, series, takeaway, name, counts=None, kind="bars", bounds=None):
    frame = pd.DataFrame(rows, columns=columns)
    plot = chart(frame[x].astype(str), x, y, [(label, frame[column]) for label, column in series],
                 kind=kind, bounds=bounds, summary=takeaway)
    return Outcome(takeaway, {name: frame}, {name: plot}, counts)
