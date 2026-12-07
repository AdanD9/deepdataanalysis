"""Reproduce the neural-network benchmark and its threshold comparison."""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def split():
    features, target = load_breast_cancer(return_X_y=True)
    # The source codes malignant as 0. The model below uses malignant as the positive class.
    target = 1 - target
    return train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=42,
    )


def analyze():
    train_x, test_x, train_y, test_y = split()
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with threadpool_limits(limits=2):
        cv = cross_val_score(model, train_x, train_y, cv=folds)
        model.fit(train_x, train_y)
        scores = model.predict_proba(test_x)[:, 1]
    rates = []
    for threshold in np.arange(101) / 100:
        tn, fp, fn, tp = confusion_matrix(test_y, scores >= threshold, labels=[0, 1]).ravel()
        rates.append([int(value) for value in (tn, fp, fn, tp)])
    return rates, float(cv.mean()), float(roc_auc_score(test_y, scores))


def logistic_baseline():
    train_x, test_x, train_y, test_y = split()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    with threadpool_limits(limits=2):
        scores = model.fit(train_x, train_y).predict_proba(test_x)[:, 1]
    counts = confusion_matrix(test_y, scores >= 0.5, labels=[0, 1]).ravel()
    return counts.tolist(), float(roc_auc_score(test_y, scores))
