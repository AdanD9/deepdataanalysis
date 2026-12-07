from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .shared import BLUE, GREEN, ORANGE, chart_style, dataset

COLUMNS = ["Treatment", "Age", "Education", "Black", "Hispanic", "Married", "No degree",
           "1974 earnings", "1975 earnings", "1978 earnings"]
COVARIATES = COLUMNS[1:-1]


def read(name, rows):
    values = np.loadtxt(dataset(name), dtype=float)
    assert values.shape == (rows, len(COLUMNS))
    return pd.DataFrame(values, columns=COLUMNS)


def feature_matrix(data):
    covariates = data[COVARIATES].to_numpy()
    earnings = covariates[:, -2:]
    return np.column_stack([covariates[:, :-2], np.log1p(earnings), earnings == 0])


def crossfit(data):
    treatment = data["Treatment"].to_numpy().astype(bool)
    outcome = data["1978 earnings"].to_numpy()
    features = feature_matrix(data)
    propensity = np.zeros(len(data))
    counterfactual = np.zeros(len(data))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, treatment):
        propensity_model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
        propensity_model.fit(features[train], treatment[train])
        propensity[test] = propensity_model.predict_proba(features[test])[:, 1]
        controls = train[~treatment[train]]
        model = make_pipeline(StandardScaler(), Ridge(alpha=20))
        model.fit(features[controls], outcome[controls])
        counterfactual[test] = model.predict(features[test])
    return treatment, outcome, propensity, counterfactual


def effect(treated, control, weights=None):
    if weights is None:
        weights = np.ones(len(control))
    t_mean = treated.mean()
    c_mean = np.average(control, weights=weights)
    estimate = t_mean - c_mean
    variance = (treated.var(ddof=1) / len(treated)
                + np.sum((weights * (control - c_mean)) ** 2) / weights.sum() ** 2)
    return estimate, estimate - 1.96 * np.sqrt(variance), estimate + 1.96 * np.sqrt(variance)


def balance_table(data, treatment, weights):
    treated = data.loc[treatment, COVARIATES].to_numpy()
    control = data.loc[~treatment, COVARIATES].to_numpy()
    denominator = np.sqrt((treated.var(axis=0, ddof=1) + control.var(axis=0, ddof=1)) / 2)
    treated_means = treated.mean(axis=0)
    return pd.DataFrame({"Covariate": COVARIATES,
                         "Unweighted SMD": (treated_means - control.mean(axis=0)) / denominator,
                         "Weighted SMD": (treated_means - np.average(control, axis=0, weights=weights)) / denominator})


def analyze():
    treated = read("nswre74_treated.txt", 185)
    randomized = read("nswre74_control.txt", 260)
    survey = read("cps3_controls.txt", 429)
    observational = pd.concat([treated, survey], ignore_index=True)
    treatment, outcome, propensity, prediction = crossfit(observational)
    resid = outcome - prediction
    benchmark = effect(treated["1978 earnings"].to_numpy(), randomized["1978 earnings"].to_numpy())
    crude = effect(outcome[treatment], outcome[~treatment])
    adjustment = (resid[treatment].mean(), np.nan, np.nan)
    estimates = [("Randomized benchmark", *benchmark), ("CPS3 unadjusted", *crude),
                 ("CPS3 outcome regression", *adjustment)]
    sensitivity = []
    for cap in (0.50, 0.65, 0.80, 0.99):
        limited = np.minimum(propensity[~treatment], cap)
        weights = limited / (1 - limited)
        weighted = effect(resid[treatment], resid[~treatment], weights)
        balance = balance_table(observational, treatment, weights)
        sensitivity.append({"Propensity cap": cap, "Adjusted contrast ($)": weighted[0],
                            "Controls affected": int((propensity[~treatment] > cap).sum()),
                            "Effective control n": weights.sum() ** 2 / np.sum(weights ** 2),
                            "Weight on top 10 (%)": 100 * np.sort(weights)[-10:].sum() / weights.sum(),
                            "Largest absolute SMD": balance["Weighted SMD"].abs().max()})
        if cap == 0.99:
            estimates.append(("CPS3 augmented weighting", *weighted))
            main_balance = balance
    result = pd.DataFrame(estimates, columns=["Estimator", "Contrast ($)", "95% low ($)", "95% high ($)"])
    return result, pd.DataFrame(sensitivity), main_balance, propensity, treatment


def plot_overlap(propensity, treatment):
    chart_style()
    figure, axis = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    bins = np.linspace(0, 1, 16)
    for mask, label, color in ((treatment, "NSW treated", BLUE), (~treatment, "CPS3 controls", ORANGE)):
        axis.hist(propensity[mask], bins=bins, weights=np.full(mask.sum(), 1 / mask.sum()),
                  histtype="step", linewidth=2.1, label=label, color=color)
    axis.set(xlabel="Out-of-fold propensity to be in the NSW treated group", ylabel="Fraction within group", xlim=(0, 1))
    axis.legend()
    axis.grid(axis="y")
    return figure


def plot_balance(balance):
    chart_style()
    figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    axis.axvspan(-0.10, 0.10, color="#e8f0f3")
    axis.scatter(balance["Unweighted SMD"], balance["Covariate"], color=ORANGE, label="Unweighted")
    axis.scatter(balance["Weighted SMD"], balance["Covariate"], color=GREEN, marker="s", label="Weighted, cap 0.99")
    axis.axvline(0, color="#526174", lw=1)
    axis.set(xlabel="Standardized mean difference (NSW treated minus CPS3 controls)")
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    axis.grid(axis="x")
    return figure
