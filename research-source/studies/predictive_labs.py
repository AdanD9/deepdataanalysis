"""Four predictive studies using explicit out-of-sample comparisons."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .lab_output import chart
from .shared import dataset


def energy():
    with ZipFile(dataset("energy-efficiency.zip")) as source:
        frame = pd.read_excel(BytesIO(source.read("ENB2012_data.xlsx")), engine="openpyxl")
    features = frame.iloc[:, :8].to_numpy()
    targets = frame.iloc[:, 8:].to_numpy()
    groups = features[:, 0]
    assert len(frame) == 768 and len(np.unique(groups)) == 12
    folds = list(LeaveOneGroupOut().split(features, groups=groups))
    rows = []
    with threadpool_limits(limits=2):
        for target, objective in zip(targets.T, ["Heating", "Cooling"], strict=True):
            for train, test in folds:
                models = {
                    "Training median": np.full(len(test), np.median(target[train])),
                    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5)).fit(features[train], target[train]).predict(features[test]),
                    "Boosted trees": HistGradientBoostingRegressor(max_iter=140, min_samples_leaf=14, l2_regularization=2,
                                                                   early_stopping=False, random_state=42).fit(features[train], target[train]).predict(features[test]),
                }
                for name, prediction in models.items():
                    rows.append((objective, groups[test[0]], name, mean_absolute_error(target[test], prediction),
                                 float(np.mean(prediction - target[test]))))
    folds_table = pd.DataFrame(rows, columns=["Load", "Compactness", "Model", "MAE", "Signed error"])
    aggregate = folds_table.groupby(["Load", "Model"], sort=False, as_index=False)[["MAE", "Signed error"]].mean()
    order = ["Training median", "Ridge", "Boosted trees"]
    plots = {}
    for objective in ("Heating", "Cooling"):
        subset = folds_table[folds_table["Load"].eq(objective)]
        pivot = subset.pivot(index="Compactness", columns="Model", values="MAE")
        plots[objective.lower()] = chart([f"{v:.2f}" for v in pivot.index], "Held-out relative compactness", "Mean absolute error",
            [(name, pivot[name]) for name in order], summary="Each group holds out one building form across all glazing and orientation variants.")
    chart_data = aggregate.pivot(index="Load", columns="Model", values="MAE").loc[["Heating", "Cooling"]]
    best = aggregate.loc[aggregate.groupby("Load", sort=False)["MAE"].idxmin()]
    summary = " ".join(f"{row.Model} had the lowest {row.Load.lower()} MAE at {row.MAE:.2f}." for row in best.itertuples())
    plots["overall"] = chart(chart_data.index, "Load to predict", "Mean absolute error",
        [(name, chart_data[name]) for name in order], summary=summary)
    form_best = folds_table[folds_table["Model"].eq("Boosted trees")].sort_values("MAE", ascending=False).head(6)
    return {"tables": [("Results across 12 held-out forms", aggregate),
                        ("Six largest boosted-tree errors by held-out form", form_best)],
            "plots": plots, "takeaway": summary}


def shift_right(images):
    grid = images.reshape(-1, 8, 8)
    shifted = np.zeros_like(grid)
    shifted[:, :, 1:] = grid[:, :, :-1]
    return shifted.reshape(-1, 64)


def digits():
    images, target = load_digits(return_X_y=True)
    train, test = train_test_split(np.arange(len(target)), test_size=.25, stratify=target, random_state=42)
    clean = images[test] / 16
    noise = np.random.default_rng(42).normal(0, .18, size=clean.shape)
    sets = {"Clean": clean, "Shifted right": shift_right(clean), "Pixel noise": np.clip(clean + noise, 0, 1)}
    original = images[train] / 16
    augmented = np.vstack([original, shift_right(original)])
    models = {
        "Logistic": (LogisticRegression(C=3, max_iter=1200), original, target[train]),
        "RBF SVM": (SVC(C=5), original, target[train]),
        "RBF SVM + shifts": (SVC(C=5), augmented, np.tile(target[train], 2)),
    }
    results, recall = [], {}
    with threadpool_limits(limits=2):
        for name, (model, features, labels) in models.items():
            model.fit(features, labels)
            for variant, values in sets.items():
                predicted = model.predict(values)
                results.append((name, variant, accuracy_score(target[test], predicted),
                                f1_score(target[test], predicted, average="macro")))
                matrix = confusion_matrix(target[test], predicted, labels=np.arange(10), normalize="true")
                recall[name, variant] = matrix.diagonal() * 100
    report = pd.DataFrame(results, columns=["Model", "Test images", "Accuracy", "Macro F1"])
    pivot = report.pivot(index="Test images", columns="Model", values="Accuracy").loc[list(sets)]
    drop = 100 * (pivot.loc["Clean", "RBF SVM"] - pivot.loc["Shifted right", "RBF SVM"])
    recovered = 100 * pivot.loc["Shifted right", "RBF SVM + shifts"]
    takeaway = (f"A one-pixel shift lowered RBF SVM accuracy by {drop:.1f} percentage points. "
                f"Adding shifted copies to training raised accuracy on those shifted test images to {recovered:.1f}%.")
    per_digit = pd.DataFrame({f"{name} · shifted recall (%)": recall[name, "Shifted right"] for name in models})
    per_digit.insert(0, "Digit", np.arange(10))
    plots = {"stress": chart(pivot.index, "Test image variant", "Accuracy (%)",
        [(name, pivot[name] * 100) for name in models], "%", bounds=[0, 100], summary=takeaway)}
    for key, variant in (("clean", "Clean"), ("shift", "Shifted right")):
        plots[key] = chart([str(n) for n in range(10)], "True digit", "Recall (%)",
            [(name, recall[name, variant]) for name in models], "%", bounds=[0, 100],
            summary=f"{variant} test images are grouped by their actual digit.")
    return {"tables": [("Same 450 test images under three conditions", report), ("Recall after the shift", per_digit)],
            "plots": plots, "takeaway": takeaway, "example": [values[0] for values in sets.values()]}


def display_digit_example(images):
    from matplotlib import pyplot as plt

    _, panels = plt.subplots(1, 3, figsize=(6.5, 2.4), layout="constrained")
    for panel, pixels, heading in zip(panels, images, ("Clean", "Shifted right", "Pixel noise"), strict=True):
        panel.imshow(pixels.reshape(8, 8), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        panel.set_title(heading)
        panel.set_axis_off()
    plt.show()


def _feature_split(frame, exclude):
    features = frame.drop(columns=exclude)
    groups = pd.util.hash_pandas_object(features, index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=.25, random_state=42)
    train, test = next(splitter.split(features, groups=groups))
    assert not set(groups.iloc[train]).intersection(groups.iloc[test])
    return features, train, test


def wine():
    with ZipFile(dataset("wine-quality.zip")) as source:
        tables = {color: pd.read_csv(source.open(f"winequality-{color.lower()}.csv"), sep=";")
                  for color in ("Red", "White")}
    parts = {color: _feature_split(frame, "quality") for color, frame in tables.items()}
    rows = []
    with threadpool_limits(limits=2):
        for color, (features, train, _) in parts.items():
            y_train = tables[color]["quality"].iloc[train]
            models = {
                "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=7)),
                "Boosted trees": HistGradientBoostingRegressor(max_iter=170, max_leaf_nodes=15, min_samples_leaf=22,
                                                                early_stopping=False, random_state=42),
            }
            for model in models.values():
                model.fit(features.iloc[train], y_train)
            for target, (other_features, _, test) in parts.items():
                y = tables[target]["quality"].iloc[test].to_numpy()
                tested = {"Training median": np.repeat(np.median(y_train), len(y))}
                tested.update({name: model.predict(other_features.iloc[test]) for name, model in models.items()})
                for name, prediction in tested.items():
                    rows.append((f"{color} → {target}", target, len(y), name, mean_absolute_error(y, prediction),
                                 float(np.mean(prediction - y))))
    report = pd.DataFrame(rows, columns=["Training → test", "Test color", "Test samples", "Model", "MAE", "Signed error"])
    names = ["Training median", "Ridge", "Boosted trees"]
    orders = ["Red → Red", "Red → White", "White → Red", "White → White"]
    error = report.pivot(index="Training → test", columns="Model", values="MAE").loc[orders]
    bias = report.pivot(index="Training → test", columns="Model", values="Signed error").loc[orders]
    gap = error.loc["Red → White", "Boosted trees"] - error.loc["White → White", "Boosted trees"]
    takeaway = f"On the same white-wine test set, red-trained boosting changed MAE by {gap:+.3f} rating points versus white-trained boosting."
    plots = {
        "error": chart(orders, "Training → test", "MAE (rating points)", [(name, error[name]) for name in names], summary=takeaway),
        "bias": chart(orders, "Training → test", "Signed error (rating points)", [(name, bias[name]) for name in names],
                      summary="Positive bars mean predicted ratings were higher than observed ratings on average."),
    }
    return {"tables": [("Within-color and cross-color tests", report)], "plots": plots, "takeaway": takeaway}


def beans():
    with ZipFile(dataset("dry-bean.zip")) as source:
        frame = pd.read_excel(BytesIO(source.read("DryBeanDataset/Dry_Bean_Dataset.xlsx")), engine="openpyxl")
    features, train, test = _feature_split(frame, "Class")
    y = frame["Class"].astype(str).to_numpy()
    classes = sorted(set(y))
    assert len(classes) == 7 and len(frame) == 13611
    models = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1200)),
        "Random forest": RandomForestClassifier(n_estimators=160, min_samples_leaf=3, n_jobs=2, random_state=42),
    }
    rows, recalls, predicted_scores = [], {}, {}
    with threadpool_limits(limits=2):
        for name, model in models.items():
            model.fit(features.iloc[train], y[train])
            probability = model.predict_proba(features.iloc[test])
            predicted = model.classes_[probability.argmax(axis=1)]
            predicted_scores[name] = (probability.max(axis=1), predicted == y[test])
            rows.append((name, accuracy_score(y[test], predicted), f1_score(y[test], predicted, average="macro")))
            recalls[name] = confusion_matrix(y[test], predicted, labels=classes, normalize="true").diagonal() * 100
    scores = pd.DataFrame(rows, columns=["Model", "Accuracy", "Macro F1"])
    class_table = pd.DataFrame({"Class": classes, "Test grains": [int((y[test] == name).sum()) for name in classes],
                               **{f"{name} recall (%)": series for name, series in recalls.items()}})
    thresholds = (.5, .65, .75, .85, .90, .95)
    summary_rows = []
    for name, (confidence, correctness) in predicted_scores.items():
        for threshold in thresholds:
            accepted = confidence >= threshold
            assert accepted.any()
            summary_rows.append((name, threshold, 100 * accepted.mean(), 100 * correctness[accepted].mean()))
    threshold_table = pd.DataFrame(summary_rows, columns=["Model", "Minimum score", "Kept (%)", "Accuracy among kept (%)"])
    plots = {"classes": chart(classes, "True bean variety", "Recall (%)", list(recalls.items()), "%",
        bounds=[0, 100], summary="Per-variety recall distinguishes the hard cases from classes with near-perfect recognition.")}
    for label, field in (("kept", "Kept (%)"), ("accepted", "Accuracy among kept (%)")):
        pivot = threshold_table.pivot(index="Minimum score", columns="Model", values=field)
        plots[label] = chart([f"{value:.2f}" for value in pivot.index], "Minimum model score", field,
            [(name, pivot[name]) for name in models], "%", kind="line", bounds=[0, 100],
            summary="A higher cutoff puts more grains aside for review.")
    tail = threshold_table[(threshold_table["Model"] == "Random forest") & (threshold_table["Minimum score"] == .90)].iloc[0]
    takeaway = f"At a 0.90 score cutoff, the random forest kept {tail['Kept (%)']:.1f}% of the test grains; {tail['Accuracy among kept (%)']:.1f}% of those were correct."
    return {"tables": [("Held-out bean grains", scores), ("Recall by true variety", class_table),
                        ("Coverage and accuracy at three cutoffs", threshold_table[threshold_table["Minimum score"].isin([.50, .75, .90])])],
            "plots": plots, "takeaway": takeaway}
