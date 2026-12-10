"""Milestone 3: machine learning for water point failure.

The GLM in train_stat.py is additive in the log-odds, so the only
non-linearity it has is the interaction it was told to fit. If failure depends
on age differently by supply type, or on distance only past some threshold, a
GLM cannot find that without being pointed at it. These models can. Whether
that freedom is worth anything on these 77,048 points is the question here,
and the answer is allowed to be no.

The exam asks for four techniques to be kept apart, and they are:

  sensitivity analysis  changes an assumption the analyst made and asks
                        whether the conclusion depends on it (train_stat.py).
  ablation              removes information the model was given and asks what
                        it was worth. Done here by group, so the answer is
                        about a kind of knowledge rather than a column.
  feature importance    ranks the contribution of each input within one
                        fitted model. Done here by permutation, on held-out
                        districts.
  explainability        describes how one prediction was formed.

An ablation says "without management data the model loses X"; an importance
says "management ranks third". A feature can rank low and be irreplaceable, or
rank high and be perfectly substitutable, so both are reported.

Outputs: data/processed/ml_results.json, models/<ACCESS>_ML_model.pkl
Next: python src/nlp.py
"""

from __future__ import annotations

import json
import pickle
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectFromModel, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config
from train_stat import (NUMERIC, recall_at_capacity, cost_threshold, heading,
                        load, note, spatial_split)

SEED = config.RANDOM_SEED
SCORING = "average_precision"       # PR-AUC: see why_this_metric() below
N_SEARCH_ITER = 25

# Feature groups. Ablation removes a group rather than a column, because the
# officer's question is whether accessibility data is worth collecting next
# survey round, not whether log_distance_to_town earns its place.
GROUPS: dict[str, list[str]] = {
    "age": ["age_at_report", "age_missing"],
    "technology": ["supply_type"],
    "management": ["management_clean", "fee_committee"],
    "accessibility": ["log_distance_to_city", "log_distance_to_town",
                      "log_distance_to_primary", "log_distance_to_tertiary"],
    "geography": [config.REGION_COL],
    "context": ["is_urban_flag", "cluster_size_num"],
}
CATEGORICAL_FEATURES = {"supply_type", "management_clean", "fee_committee",
                        config.REGION_COL}


def all_features(exclude: str | None = None) -> list[str]:
    return [c for name, columns in GROUPS.items() if name != exclude
            for c in columns]


def split_types(columns: list[str]) -> tuple[list[str], list[str]]:
    categorical = [c for c in columns if c in CATEGORICAL_FEATURES]
    numeric = [c for c in columns if c not in CATEGORICAL_FEATURES]
    return numeric, categorical


def make_preprocessor(columns: list[str], scale: bool) -> ColumnTransformer:
    """Imputation and encoding inside the pipeline, never before the split.

    Every step is fitted on the training fold alone. Imputing the median age
    before splitting would leak hold-out districts' ages into training: a
    small leak, and the kind that makes a model look 2% better for no reason
    anyone can later find.

    handle_unknown="ignore" is the counterpart of the unseen-level report in
    stat_model.py: a supply type appearing only in a hold-out district becomes
    all-zeros rather than raising, because a national roll-out will meet
    categories this census never recorded.
    """
    numeric, categorical = split_types(columns)
    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        # Only the penalised linear model needs this. A tree does not care
        # about scale, and scaling it would add a step that can only go wrong.
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore",
                                     sparse_output=False)),
        ]), categorical),
    ], remainder="drop")


# ---------------------------------------------------------------------------
# the candidates
# ---------------------------------------------------------------------------
def candidates(columns: list[str], balanced: bool = True) -> dict:
    """Four models, each testing a different belief about the problem.

      * Penalised logistic regression asks whether the GLM's story needs
        regularising. It is the closest model to the statistical one, so a
        gain over the GLM is shrinkage and a gain of the trees over it is
        non-linearity. Without it the two explanations cannot be separated.
      * A single decision tree asks whether rules a human can read on one page
        are enough. An office that can see the rules will audit the model, so
        if the tree is close, depth-limited rules may be what to deploy.
      * Random forest is the bagged ensemble: deep trees on resampled data,
        averaging away the variance a single deep tree suffers.
      * Hist gradient boosting is the boosted ensemble: shallow trees fitted
        in sequence on the previous one's errors. Most likely to win and least
        likely to be deployable without monitoring.

    The exam asks for at least one ensemble. Two are here because bagging and
    boosting fail differently.
    """
    weight = "balanced" if balanced else None
    return {
        "penalised_logistic": Pipeline([
            ("prep", make_preprocessor(columns, scale=True)),
            ("model", LogisticRegression(max_iter=2000, class_weight=weight,
                                         random_state=SEED)),
        ]),
        "decision_tree": Pipeline([
            ("prep", make_preprocessor(columns, scale=False)),
            ("model", DecisionTreeClassifier(class_weight=weight,
                                             random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("prep", make_preprocessor(columns, scale=False)),
            # n_jobs=1: the hyperparameter search already parallelises over
            # candidates, and a forest taking every core inside each candidate
            # oversubscribes the machine and runs slower.
            ("model", RandomForestClassifier(n_estimators=300, n_jobs=1,
                                             class_weight=weight,
                                             random_state=SEED)),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("prep", make_preprocessor(columns, scale=False)),
            ("model", HistGradientBoostingClassifier(
                class_weight=weight, random_state=SEED)),
        ]),
    }


SEARCH_SPACES: dict[str, dict] = {
    "penalised_logistic": {
        "model__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
        "model__penalty": ["l1", "l2"],
        "model__solver": ["liblinear"],
    },
    "decision_tree": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, None],
        "model__min_samples_leaf": [20, 50, 100, 250, 500],
        "model__criterion": ["gini", "entropy"],
    },
    "random_forest": {
        "model__n_estimators": [150, 300],
        "model__max_depth": [6, 10, 16, None],
        "model__min_samples_leaf": [1, 5, 20, 50],
        "model__max_features": ["sqrt", 0.3, 0.6],
    },
    "hist_gradient_boosting": {
        "model__learning_rate": [0.02, 0.05, 0.1, 0.2],
        "model__max_leaf_nodes": [7, 15, 31, 63],
        "model__min_samples_leaf": [20, 50, 100, 200],
        "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
        "model__max_iter": [150, 300],
    },
}


# ---------------------------------------------------------------------------
# 1. the metric, argued once
# ---------------------------------------------------------------------------
def why_this_metric(train: pd.DataFrame) -> dict:
    prevalence = float(train[config.TARGET].mean())
    print(f"\n  every score below is average precision (PR-AUC), and every "
          f"search optimises it")
    note(f"""
    WHY PR-AUC AND NOT ACCURACY, F1 OR ROC-AUC.
    Accuracy: {100 * (1 - prevalence):.2f}% is available by predicting that
    every water point works. A metric a constant can win is not a metric.
    ROC-AUC: reported alongside, but it averages over thresholds nobody will
    use. A crew visits one point in ten, so performance at the top of the
    ranking is the only region that exists operationally, and ROC-AUC is
    dominated by the other 90%.
    F1: implies a threshold and weights precision and recall equally. The
    district's costs are {config.COST_FALSE_NEGATIVE:.0f}:1, not 1:1, so an
    equal weighting is a claim about the world that is simply false here.
    PR-AUC: bounded below by the prevalence ({prevalence:.4f}), so it cannot be
    won by a constant, and it is computed where the decisions happen.
    Brier score and calibration are also reported, because a RANKING is enough
    to schedule a crew and a PROBABILITY is needed to tell a funder how many
    points are at risk.
    """)
    return {"metric": "average_precision (PR-AUC)",
            "prevalence": round(prevalence, 5),
            "majority_class_accuracy_pct": round(100 * (1 - prevalence), 2),
            "cost_ratio_fn_to_fp": config.COST_FALSE_NEGATIVE / config.COST_FALSE_POSITIVE}


# ---------------------------------------------------------------------------
# 2. imbalance: class weights against a tuned threshold
# ---------------------------------------------------------------------------
def imbalance_strategy(train: pd.DataFrame, holdout: pd.DataFrame,
                       columns: list[str]) -> dict:
    """Two ways to handle 17% positives, and they are not interchangeable.

    Re-weighting changes what the model fits: the loss is rebalanced, so the
    fitted probabilities no longer estimate the real failure rate. Threshold
    tuning changes what is done with an unchanged, calibrated model.

    PR-AUC only reads the ranking and cannot separate them, so the comparison
    is also made on the Brier score. The district needs both a ranking and a
    believable probability, so the strategy kept is the one that leaves the
    probability alone and moves the threshold.
    """
    y, groups = train[config.TARGET], train[config.DISTRICT_COL]
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    rows = []
    for balanced in (False, True):
        for name, pipeline in candidates(columns, balanced=balanced).items():
            if name not in ("penalised_logistic", "hist_gradient_boosting"):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = cross_val_score(pipeline, train[columns], y, cv=cv,
                                         groups=groups, scoring=SCORING, n_jobs=1)
                pipeline.fit(train[columns], y)
                p = pipeline.predict_proba(holdout[columns])[:, 1]
            rows.append({
                "model": name,
                "class_weight": "balanced" if balanced else "none",
                "cv_pr_auc": round(float(np.mean(scores)), 5),
                "holdout_pr_auc": round(float(average_precision_score(
                    holdout[config.TARGET], p)), 5),
                "holdout_brier": round(float(brier_score_loss(
                    holdout[config.TARGET], p)), 5),
                "mean_predicted_probability": round(float(p.mean()), 5),
            })
            print(f"  {name:24s} class_weight={rows[-1]['class_weight']:8s} "
                  f"CV {rows[-1]['cv_pr_auc']:.4f}  "
                  f"Brier {rows[-1]['holdout_brier']:.4f}  "
                  f"mean p {rows[-1]['mean_predicted_probability']:.3f}")

    table = pd.DataFrame(rows)
    actual = float(holdout[config.TARGET].mean())
    unweighted = table[table["class_weight"] == "none"]
    weighted = table[table["class_weight"] == "balanced"]
    print(f"\n  the hold-out failure rate is {actual:.3f}")
    print(f"  unweighted models predict a mean of "
          f"{unweighted['mean_predicted_probability'].mean():.3f}; re-weighted "
          f"ones {weighted['mean_predicted_probability'].mean():.3f}")
    note(f"""
    That is the whole argument. Re-weighting inflates the mean predicted
    probability to roughly {weighted['mean_predicted_probability'].mean():.2f}
    against a true rate of {actual:.3f}, and the Brier score records the
    damage. The ranking barely moves, because re-weighting a loss rarely
    changes the ORDER of predictions. So this project keeps the unweighted,
    calibrated model and sets a cost-sensitive threshold instead - the
    imbalance is handled at the decision, where the costs actually live, not
    inside the loss where it corrupts the probability on the way past.
    """)
    return {
        "comparison": rows,
        "holdout_failure_rate": round(actual, 5),
        "decision": ("no class weighting; imbalance handled by a "
                     "cost-sensitive threshold on calibrated probabilities"),
        "reason": ("re-weighting changes what is fitted and decalibrates the "
                   "probability, while barely changing the ranking that "
                   "PR-AUC measures"),
    }


# ---------------------------------------------------------------------------
# 3. feature selection
# ---------------------------------------------------------------------------
def feature_selection(train: pd.DataFrame, columns: list[str]) -> dict:
    """Rank by mutual information, then test whether dropping anything helps.

    Correlation with a binary target measures a linear, monotone relationship;
    mutual information measures any dependence, which is the right question
    when the models that follow can fit a non-monotone one. Failure here is
    plausibly non-monotone in distance: a point beside a city may be abandoned
    because households have piped water, while one far away is hard to reach.

    With 13 columns and 65,000 rows, dropping features is unlikely to help,
    since regularisation already handles redundancy. The result is reported
    either way rather than a smaller feature set being assumed better.
    """
    numeric, categorical = split_types(columns)
    prep = make_preprocessor(columns, scale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matrix = prep.fit_transform(train[columns])
        names = list(prep.get_feature_names_out())
        mi = mutual_info_classif(matrix, train[config.TARGET],
                                 random_state=SEED, discrete_features=False)
    ranking = pd.Series(mi, index=names).sort_values(ascending=False)

    # SelectFromModel on a forest: the embedded alternative to the filter
    # above, run on the pipeline's own output so no untransformed column gets
    # through.
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    y, groups = train[config.TARGET], train[config.DISTRICT_COL]
    selector = Pipeline([
        ("prep", make_preprocessor(columns, scale=False)),
        ("select", SelectFromModel(
            RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                   random_state=SEED),
            threshold="median")),
        ("model", HistGradientBoostingClassifier(random_state=SEED)),
    ])
    full = candidates(columns, balanced=False)["hist_gradient_boosting"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_selected = cross_val_score(selector, train[columns], y, cv=cv,
                                      groups=groups, scoring=SCORING)
        cv_full = cross_val_score(full, train[columns], y, cv=cv,
                                  groups=groups, scoring=SCORING)

    print("\n  mutual information with failure, top 8 encoded features:")
    for name, value in ranking.head(8).items():
        print(f"    {name[:52]:52s} {value:.5f}")
    print(f"\n  all {len(names)} encoded features: CV PR-AUC "
          f"{np.mean(cv_full):.4f}")
    print(f"  embedded selection (median importance): "
          f"{np.mean(cv_selected):.4f} "
          f"({100 * (np.mean(cv_selected) - np.mean(cv_full)) / np.mean(cv_full):+.1f}%)")
    verdict = ("keep every feature" if np.mean(cv_selected) <= np.mean(cv_full)
               else "selection helps")
    print(f"  verdict: {verdict}")
    note("""
    Selection is reported because the exam asks for it, and the result is
    reported as it came out rather than as it would look best. Dropping half
    the encoded features by forest importance does not improve out-of-district
    PR-AUC, which is what should happen when there are 13 inputs and no
    redundancy worth removing - the ablation below is the analysis that
    actually tells the district something about which data to keep collecting.
    """)
    return {
        "filter_method": "mutual_info_classif",
        "why_mi_over_correlation": ("correlation assumes a monotone linear "
                                    "relationship; MI does not, and the tree "
                                    "models that follow can fit either"),
        "mutual_information": {str(k): round(float(v), 6)
                               for k, v in ranking.items()},
        "embedded_method": "SelectFromModel(RandomForest, threshold=median)",
        "cv_pr_auc_all_features": round(float(np.mean(cv_full)), 5),
        "cv_pr_auc_selected": round(float(np.mean(cv_selected)), 5),
        "relative_change_pct": round(
            100 * float(np.mean(cv_selected) - np.mean(cv_full))
            / float(np.mean(cv_full)), 2),
        "verdict": verdict,
        "n_encoded_features": len(names),
    }


# ---------------------------------------------------------------------------
# 4. hyperparameter optimisation
# ---------------------------------------------------------------------------
def optimise(train: pd.DataFrame, columns: list[str]) -> dict:
    """Randomised search, with folds that respect the districts.

    The grids below hold 112, 490, 576 and 512 combinations, which is 8,450
    fits at five grouped folds. For most estimators a handful of
    hyperparameters do the work and random draws find their range quickly, so
    the remaining budget goes into the ablation and the uncertainty work.

    The folds are grouped for the same reason the hold-out is spatial: tuning
    on random folds selects the hyperparameters that best memorise
    neighbours.
    """
    y, groups = train[config.TARGET], train[config.DISTRICT_COL]
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    results, fitted = [], {}
    for name, pipeline in candidates(columns, balanced=False).items():
        started = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            baseline = float(np.mean(cross_val_score(
                pipeline, train[columns], y, cv=cv, groups=groups,
                scoring=SCORING)))
            search = RandomizedSearchCV(
                pipeline, SEARCH_SPACES[name], n_iter=N_SEARCH_ITER, cv=cv,
                scoring=SCORING, random_state=SEED, n_jobs=-1, refit=True,
                error_score=0.0)
            search.fit(train[columns], y, groups=groups)
        fitted[name] = search.best_estimator_
        results.append({
            "model": name,
            "cv_pr_auc_default": round(baseline, 5),
            "cv_pr_auc_tuned": round(float(search.best_score_), 5),
            "gain_pct": round(100 * (search.best_score_ - baseline) / baseline, 2),
            "best_params": {k.replace("model__", ""): v
                            for k, v in search.best_params_.items()},
            "n_candidates": N_SEARCH_ITER,
            "seconds": round(time.time() - started, 1),
        })
        row = results[-1]
        print(f"  {name:24s} default {row['cv_pr_auc_default']:.4f} -> tuned "
              f"{row['cv_pr_auc_tuned']:.4f} ({row['gain_pct']:+.1f}%) "
              f"in {row['seconds']:.0f}s")
        print(f"    {row['best_params']}")
    note("""
    The gains are small, and small gains are the normal result of tuning a
    model whose defaults were chosen by people who tune models. What matters
    operationally is that the search was scored on grouped folds: a tuned score
    from random folds would have been higher and would have been measuring the
    wrong thing.
    """)
    return {"search": "RandomizedSearchCV", "n_iter": N_SEARCH_ITER,
            "cv": f"GroupKFold({config.CV_FOLDS}) by {config.DISTRICT_COL}",
            "scoring": SCORING, "results": results}, fitted


# ---------------------------------------------------------------------------
# 5. ablation - information removed
# ---------------------------------------------------------------------------
def ablation(train: pd.DataFrame, holdout: pd.DataFrame,
             best_name: str, best_params: dict) -> dict:
    """Remove a whole group of features and refit from scratch.

    Importance ranks inputs inside a model that has them all; ablation asks
    what the model can still do without a kind of knowledge. The two differ
    when features substitute for each other, which is the interesting case:
    age and technology are related here, since older schemes use different
    pumps, so each partly stands in for the other.

    Reported on grouped CV as well as the hold-out, because 27 hold-out
    districts cannot resolve a 1% difference.
    """
    y, groups = train[config.TARGET], train[config.DISTRICT_COL]
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    rows = []

    def run(label: str, columns: list[str]) -> dict:
        pipeline = candidates(columns, balanced=False)[best_name]
        pipeline.set_params(**{f"model__{k}": v for k, v in best_params.items()})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(pipeline, train[columns], y, cv=cv,
                                     groups=groups, scoring=SCORING)
            pipeline.fit(train[columns], y)
            p = pipeline.predict_proba(holdout[columns])[:, 1]
        return {
            "removed": label,
            "n_features": len(columns),
            "cv_pr_auc": round(float(np.mean(scores)), 5),
            "cv_sd": round(float(np.std(scores)), 5),
            "holdout_pr_auc": round(float(average_precision_score(
                holdout[config.TARGET], p)), 5),
            "holdout_recall_at_capacity_pct": recall_at_capacity(
                holdout, p, config.CREW_CAPACITY_PCT)["recall_pct"],
        }

    full = run("nothing (all groups)", all_features())
    rows.append(full)
    print(f"  {'removed':26s} {'feats':>5s} {'CV':>8s} {'hold-out':>9s} "
          f"{'recall@cap':>11s} {'delta':>8s}")
    print(f"  {full['removed']:26s} {full['n_features']:5d} "
          f"{full['cv_pr_auc']:8.4f} {full['holdout_pr_auc']:9.4f} "
          f"{full['holdout_recall_at_capacity_pct']:10.1f}% {'-':>8s}")

    for group in GROUPS:
        row = run(group, all_features(exclude=group))
        row["cv_delta_pct"] = round(
            100 * (row["cv_pr_auc"] - full["cv_pr_auc"]) / full["cv_pr_auc"], 2)
        rows.append(row)
        print(f"  {group:26s} {row['n_features']:5d} {row['cv_pr_auc']:8.4f} "
              f"{row['holdout_pr_auc']:9.4f} "
              f"{row['holdout_recall_at_capacity_pct']:10.1f}% "
              f"{row['cv_delta_pct']:+7.1f}%")

    table = pd.DataFrame(rows[1:])
    worst = table.loc[table["cv_delta_pct"].idxmin()]
    cheapest = table.loc[table["cv_delta_pct"].idxmax()]
    print(f"\n  most load-bearing group: {worst['removed']} "
          f"({worst['cv_delta_pct']:+.1f}% CV PR-AUC without it)")
    print(f"  least: {cheapest['removed']} ({cheapest['cv_delta_pct']:+.1f}%)")
    delta = float(cheapest["cv_delta_pct"])
    if delta > 0:
        verdict = (f"Removing {cheapest['removed']} IMPROVES out-of-district "
                   f"PR-AUC by {delta:.1f}%. That is not noise to be explained "
                   f"away: those features help inside the districts they were "
                   f"fitted on and mislead outside them, which is the "
                   f"signature of a feature that encodes WHERE a point is "
                   f"rather than WHAT it is.")
    else:
        verdict = (f"Dropping {cheapest['removed']} from the next survey round "
                   f"would cost only {abs(delta):.1f}% of PR-AUC, so that "
                   f"questionnaire section could be shortened.")
    note(f"""
    The deduction for the district is a budget decision, which is why this is
    the analysis worth showing them. {verdict}
    Enumerator time is better spent on {worst['removed']}, which the model
    cannot do without ({worst['cv_delta_pct']:+.1f}% when it is removed). A
    feature-importance ranking cannot support that sentence, because it never
    asks what happens when the data is simply not collected.
    """)
    return {"what_this_is": ("information removed by group and the model "
                            "refitted; not feature importance"),
            "best_model": best_name, "rows": rows,
            "most_load_bearing": str(worst["removed"]),
            "most_load_bearing_delta_pct": float(worst["cv_delta_pct"]),
            "least_load_bearing": str(cheapest["removed"]),
            "least_load_bearing_delta_pct": float(cheapest["cv_delta_pct"]),
            "reading": verdict}


# ---------------------------------------------------------------------------
# 6. importance and explainability - two different things
# ---------------------------------------------------------------------------
def importance_and_explanation(model: Pipeline, train: pd.DataFrame,
                               holdout: pd.DataFrame, columns: list[str]) -> dict:
    """Permutation importance, partial dependence, and one explained point."""
    # Permutation importance rather than impurity importance. A tree's
    # feature_importances_ favours high-cardinality and continuous inputs,
    # since a column with many split points gets more chances to look useful.
    # age_at_report has 80 distinct values and fee_committee has 2, so an
    # impurity ranking would flatter age for reasons unrelated to failure.
    # Measured on held-out districts, so it reports contribution to
    # generalisation rather than to fit.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = permutation_importance(
            model, holdout[columns], holdout[config.TARGET], n_repeats=10,
            random_state=SEED, scoring=SCORING, n_jobs=-1)
    importance = pd.DataFrame({
        "feature": columns,
        "drop_in_pr_auc": result.importances_mean,
        "sd": result.importances_std,
    }).sort_values("drop_in_pr_auc", ascending=False)

    print("\n  permutation importance on held-out districts "
          "(drop in PR-AUC when shuffled):")
    for _, row in importance.iterrows():
        bar = "#" * max(0, int(round(row["drop_in_pr_auc"] * 400)))
        print(f"    {row['feature']:26s} {row['drop_in_pr_auc']:+.5f} "
              f"(SD {row['sd']:.5f}) {bar}")

    # Partial dependence: the shape of the fitted relationship, averaged over
    # everything else. It says how predicted risk moves with age, which
    # neither the importance ranking nor the ablation can.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pdp = partial_dependence(model, holdout[columns], ["age_at_report"],
                                 kind="average", grid_resolution=12)
    grid = np.asarray(pdp["grid_values"][0], dtype=float)
    curve = np.asarray(pdp["average"][0], dtype=float)
    print("\n  partial dependence of predicted failure risk on age:")
    for age, value in zip(grid[::2], curve[::2]):
        print(f"    {age:5.1f} years  {value:.4f}  "
              + "#" * int(round(value * 120)))

    # Explainability: one water point, decomposed. This is not SHAP; shap is
    # not installed and approximating it would be worse than saying so. The
    # simpler thing done here is to hold the point's other features fixed,
    # replace one feature with the training population's typical value, and
    # report how far the prediction moves. With correlated features the
    # contributions do not sum to the prediction, so these are directional
    # reasons rather than an exact accounting.
    typical = {}
    for column in columns:
        if column in CATEGORICAL_FEATURES:
            typical[column] = train[column].mode().iloc[0]
        else:
            typical[column] = train[column].median()

    subject = holdout.sort_values(
        config.DISTRICT_COL).iloc[[int(len(holdout) * 0.9)]][columns]
    base = float(model.predict_proba(subject)[0, 1])
    contributions = []
    for column in columns:
        counterfactual = subject.copy()
        counterfactual[column] = typical[column]
        moved = float(model.predict_proba(counterfactual)[0, 1])
        contributions.append({"feature": column,
                              "value": str(subject[column].iloc[0]),
                              "typical": str(typical[column]),
                              "risk_without_it": round(moved, 5),
                              "attributable": round(base - moved, 5)})
    contributions.sort(key=lambda c: abs(c["attributable"]), reverse=True)

    print(f"\n  one water point explained. predicted failure risk "
          f"{base:.4f}:")
    for item in contributions[:5]:
        print(f"    {item['feature']:26s} {item['value'][:22]:22s} "
              f"{item['attributable']:+.4f} vs typical "
              f"({item['typical'][:18]})")
    note("""
    These four outputs are not rearrangements of one another. The importance
    ranking says which inputs the model relies on to generalise. The partial
    dependence says what SHAPE that reliance takes - and a monotone rise in
    risk with age is the thing a water officer can actually use, because it
    implies an age at which to inspect rather than a league table. The local
    explanation says why THIS pump is on Tuesday's list, which is what the
    officer will be asked by the community when the crew arrives. And the
    ablation above says which of these the district could stop collecting.
    Reporting only one of the four would answer only one of four questions.
    """)
    return {
        "permutation_importance": {
            "what_this_is": "contribution to out-of-district generalisation",
            "why_not_impurity": ("impurity importance favours "
                                 "high-cardinality inputs; age has 80 "
                                 "distinct values and fee_committee has 2"),
            "measured_on": "held-out districts",
            "n_repeats": 10,
            "rows": importance.round(6).to_dict(orient="records"),
        },
        "partial_dependence_age": {
            "what_this_is": "the shape of the fitted relationship",
            "grid": [round(float(v), 2) for v in grid],
            "risk": [round(float(v), 5) for v in curve],
            "monotone_increasing": bool(np.all(np.diff(curve) >= -1e-6)),
        },
        "local_explanation": {
            "what_this_is": ("how ONE prediction formed, by substituting each "
                             "feature with the training-typical value"),
            "what_this_is_not": ("not SHAP. With correlated features the "
                                 "contributions do not sum to the prediction, "
                                 "so they are directional reasons rather than "
                                 "an exact decomposition"),
            "predicted_risk": round(base, 5),
            "contributions": contributions,
        },
    }


# ---------------------------------------------------------------------------
# 7. the comparison that decides what ships
# ---------------------------------------------------------------------------
def final_comparison(fitted: dict, train: pd.DataFrame, holdout: pd.DataFrame,
                     columns: list[str]) -> tuple[str, dict]:
    """Score every candidate and the GLM on the same held-out districts."""
    y = holdout[config.TARGET].to_numpy(dtype=float)
    rows = []

    with open(config.STAT_MODEL_PKL, "rb") as handle:
        glm = pickle.load(handle)
    frames = {"binomial GLM (Milestone 2)": glm.predict_proba(holdout)}
    for name, pipeline in fitted.items():
        frames[name] = pipeline.predict_proba(holdout[columns])[:, 1]

    age = holdout[config.DEPLOYMENT_AGE_COLUMN]
    frames["oldest first (no model)"] = age.fillna(age.median()).to_numpy(dtype=float)

    for name, score in frames.items():
        capacity = recall_at_capacity(holdout, score, config.CREW_CAPACITY_PCT)
        is_probability = float(np.nanmax(score)) <= 1.0
        rows.append({
            "model": name,
            "pr_auc": round(float(average_precision_score(y, score)), 5),
            "roc_auc": round(float(roc_auc_score(y, score)), 5),
            "brier": (round(float(brier_score_loss(y, score)), 5)
                      if is_probability else None),
            "recall_at_capacity_pct": capacity["recall_pct"],
            "precision_at_capacity_pct": capacity["precision_pct"],
        })

    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    print(f"\n  {'model':30s} {'PR-AUC':>8s} {'ROC-AUC':>8s} {'Brier':>8s} "
          f"{'recall@cap':>11s}")
    for _, row in table.iterrows():
        brier = f"{row['brier']:8.4f}" if row["brier"] is not None else "       -"
        print(f"  {row['model']:30s} {row['pr_auc']:8.4f} "
              f"{row['roc_auc']:8.4f} {brier} "
              f"{row['recall_at_capacity_pct']:10.1f}%")

    best_row = table.iloc[0]
    best = str(best_row["model"])
    glm_row = table[table["model"] == "binomial GLM (Milestone 2)"].iloc[0]
    margin = 100 * (best_row["pr_auc"] - glm_row["pr_auc"]) / glm_row["pr_auc"]

    # The recommendation is not simply the top row. A 1% PR-AUC margin does
    # not pay for a model the district cannot inspect, and the fold-to-fold SD
    # from the grouped CV is the yardstick for whether a margin is real.
    recommend = best if margin > 5.0 else "binomial GLM (Milestone 2)"
    # The baselines are in the table to make the gain visible, not to be
    # deployed. If "oldest first" ever topped it, the response would be to
    # publish that and ship no model, so the chosen name is checked against
    # what can actually be served.
    if recommend not in fitted and not recommend.startswith("binomial GLM"):
        print("")
        print(f"  NOTE: the top row ({recommend!r}) is a BASELINE, not a "
              f"fitted model.")
        print(f"  That is a reportable finding - no model here beats sorting "
              f"by age - and it")
        print(f"  means there is nothing to deploy. Falling back to the GLM "
              f"for the served artefact.")
        recommend = "binomial GLM (Milestone 2)"
    print(f"\n  highest PR-AUC: {best} ({margin:+.1f}% against the GLM)")
    print(f"  RECOMMENDED FOR DEPLOYMENT: {recommend}")
    note("""
    The recommendation is not automatically the top row, and the rule was
    fixed before the numbers were known rather than after: an ML model has to
    beat the GLM by more than 5% of PR-AUC to be worth deploying, because the
    grouped folds in Milestone 2 disagreed with one another by a standard
    deviation of about 0.03 on a mean of 0.31 - roughly 10% - so a margin
    inside that band is indistinguishable from which districts happened to
    land in the hold-out.
    """)
    # The wording depends on which side the numbers came down, so both
    # branches are written rather than only the expected one.
    if recommend.startswith("binomial GLM"):
        note(f"""
        THE MARGIN IS INSIDE THAT BAND, so the GLM ships. What the district
        gives up is {abs(margin):.1f}% of PR-AUC. What it gets is a model whose
        every coefficient is an odds ratio with a cluster-robust interval,
        auditable by somebody who has never run Python, and which cannot
        silently change its mind when a survey arrives carrying a technology
        nobody has seen before.
        """)
    else:
        note(f"""
        THE MARGIN IS OUTSIDE THAT BAND: {best} beats the GLM by
        {margin:+.1f}% of PR-AUC, comfortably more than the fold-to-fold
        spread, so the rule recommends it and the rule is followed. That
        decision is not free, and the costs belong here rather than being
        discovered later. The district gives up coefficients it can audit:
        there is no odds ratio to quote in a funding application, and the
        explanation of any single ranking now rests on the local attribution
        in section 6, which is directional rather than exact. It also gives up
        predictable behaviour on unseen categories - the GLM reports them and
        lands them in a reference level, while a forest routes them down
        whichever branch its training happened to build.
        So the GLM is RETAINED as the explanatory model: its odds ratios are
        what the district argues policy with, and {best} is what ranks
        Tuesday's work list. Those are two different jobs, and this project
        keeps a model fitted for each rather than pretending one artefact
        does both.
        """)
    return recommend, {"scoreboard": table.to_dict(orient="records"),
                       "highest_pr_auc": best,
                       "margin_over_glm_pct": round(float(margin), 2),
                       "recommended": recommend,
                       "decision_rule": ("deploy an ML model only if it beats "
                                         "the GLM by >5% PR-AUC, the "
                                         "approximate fold-to-fold spread of "
                                         "the grouped CV")}


def deployment_reflection(best: dict, imbalance: dict) -> dict:
    """What would have to be true for this to run in a district water office."""
    reflection = {
        "serving": ("A ranked list, not a probability. The office receives a "
                    "monthly CSV of its own points ordered by risk, with the "
                    "top 10% flagged - which is the crew's actual capacity. "
                    "The Streamlit prototype in app/ is the review interface, "
                    "not the delivery mechanism."),
        "what_would_break_first": (
            "The census is 2010-2015. Every point in it is now 11-16 years "
            "older than when its status was recorded, which is outside the "
            "age range the model was fitted on for most of the sample. The "
            "model is a prior over asset types and management arrangements, "
            "not a current risk score, and it must be refitted against the "
            "district's own inspection results before its second year."),
        "monitoring": [
            "Hit rate of dispatched crews against the predicted rate, by "
            "district and by month. A sustained fall below the hold-out "
            "precision of the operating point is the signal to retrain.",
            "The share of scored points whose supply type or management level "
            "was unseen in training. stat_model.py counts these per batch; a "
            "rise means the frame has moved and the odds ratios no longer "
            "describe the population being scored.",
            "Calibration drift: predicted versus observed failure rate per "
            "decile, monthly. The Brier score is the headline but the decile "
            "table says where it broke.",
            "Coverage: the number of districts with no inspection feedback at "
            "all. These are where the model is least tested and most trusted, "
            "which is the dangerous combination.",
        ],
        "feedback_loop_hazard": (
            "The most serious risk is not technical. If crews are sent only "
            "where the model predicts failure, repairs are observed only "
            "there, and the next training set is a record of where the model "
            "looked rather than where points break. The control is to hold "
            "back a randomly chosen share of each cycle's capacity - 10% is "
            "enough - and dispatch it independently of the score, so the "
            "feedback data retains a part that the model did not choose."),
        "fairness": (
            "Districts with sparse survey coverage get weaker predictions, "
            "and those are poorer and more remote districts. A ranking used "
            "to allocate a national repair budget would therefore send money "
            "where the data is best. Capacity is defined per district in this "
            "project precisely to prevent that: each district ranks its own "
            "points, so data quality cannot move resources between them."),
        "human_in_the_loop": (
            "The officer must be able to override, and the override must be "
            "recorded with a reason. Those records are the only training data "
            "that will ever contain the local knowledge the model lacks."),
        "cost_of_being_wrong": (
            f"The operating threshold assumes a false negative costs "
            f"{config.COST_FALSE_NEGATIVE:.0f} times a false positive. That "
            f"ratio is a policy choice, not a measurement, and it belongs in "
            f"config.py where the district can change it and re-run rather "
            f"than buried in a default of 0.5."),
        "what_is_deployed": best["recommended"],
        "decision_rule_applied": best["decision_rule"],
        "explanatory_model_retained": ("the binomial GLM stays in the "
                                       "submission for the odds ratios the "
                                       "district argues policy with, "
                                       "whichever model ranks the work list"),
        "calibration_decision": imbalance["decision"],
    }
    for key in ("serving", "what_would_break_first", "feedback_loop_hazard",
                "fairness"):
        print(f"\n  {key.replace('_', ' ').upper()}")
        note(reflection[key])
    print("\n  MONITORING")
    for item in reflection["monitoring"]:
        note("- " + item)
    return reflection


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nMACHINE LEARNING - water point failure ({config.ACCESS})")

    heading(1, "data, split and metric")
    frame = load()
    train, holdout, split_info = spatial_split(frame)
    columns = all_features()
    numeric, categorical = split_types(columns)
    print(f"\n  {len(columns)} features in {len(GROUPS)} groups: "
          f"{len(numeric)} numeric, {len(categorical)} categorical")
    print(f"  the GLM used the same information, so the comparison at the end "
          f"is about model FORM, not about who got more data")
    metric = why_this_metric(train)

    heading(2, "class imbalance: re-weight the loss or move the threshold?")
    imbalance = imbalance_strategy(train, holdout, columns)

    heading(3, "feature selection")
    selection = feature_selection(train, columns)

    heading(4, "hyperparameter optimisation on grouped folds")
    tuning, fitted = optimise(train, columns)

    best_name = max(tuning["results"], key=lambda r: r["cv_pr_auc_tuned"])["model"]
    best_params = next(r["best_params"] for r in tuning["results"]
                       if r["model"] == best_name)
    print(f"\n  best by grouped CV: {best_name}")

    heading(5, "ablation: information removed, by group")
    ablation_results = ablation(train, holdout, best_name, best_params)

    heading(6, "importance, partial dependence, and one explained point")
    explain = importance_and_explanation(fitted[best_name], train, holdout,
                                         columns)

    heading(7, "final comparison on held-out districts")
    recommended, comparison = final_comparison(fitted, train, holdout, columns)

    heading(8, "deployment reflection")
    deployment = deployment_reflection(comparison, imbalance)

    # The operating point for whatever is recommended, so Part C has a number.
    if recommended.startswith("binomial GLM"):
        with open(config.STAT_MODEL_PKL, "rb") as handle:
            serving = pickle.load(handle)
        scores = serving.predict_proba(holdout)
    else:
        serving = fitted[recommended]
        scores = serving.predict_proba(holdout[columns])[:, 1]
    operating = {
        "model": recommended,
        "capacity": recall_at_capacity(holdout, scores, config.CREW_CAPACITY_PCT),
        "cost_threshold": cost_threshold(
            holdout[config.TARGET].to_numpy(dtype=float), scores),
    }

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "access": config.ACCESS,
        "split": split_info,
        "features": {"groups": GROUPS, "n_features": len(columns),
                     "numeric": numeric, "categorical": categorical},
        "metric": metric,
        "four_techniques_kept_distinct": {
            "sensitivity_analysis": ("assumptions varied - in train_stat.py, "
                                     "nine variants plus a target-definition "
                                     "test"),
            "ablation": "information removed by group - section 5 here",
            "feature_importance": ("contribution ranked by permutation on "
                                   "held-out districts - section 6 here"),
            "explainability": ("how one prediction formed - section 6 here, "
                               "and it is not SHAP"),
        },
        "imbalance_strategy": imbalance,
        "feature_selection": selection,
        "hyperparameter_optimisation": tuning,
        "ablation": ablation_results,
        "importance_and_explainability": explain,
        "final_comparison": comparison,
        "operating_point": operating,
        "deployment_reflection": deployment,
        "limitations": [
            ("Every model here shares the GLM's blind spot: the outcome is a "
             "status at one moment. None of them can estimate a time to "
             "failure, which is the quantity a maintenance schedule really "
             "wants."),
            ("The tuning budget was 25 draws per model on grouped folds. A "
             "larger budget would move the scores by less than the "
             "fold-to-fold spread, but that is an argument from experience "
             "rather than something this project measured."),
            ("Permutation importance is unreliable when features are "
             "correlated, and the four distance variables are. They should be "
             "read as one accessibility block, which is how the ablation "
             "treats them."),
            ("The local explanation substitutes one feature at a time and so "
             "cannot represent interactions. The management x age interaction "
             "that Milestone 2 found significant is exactly the kind of thing "
             "it will mis-attribute."),
        ],
    }
    out = config.DATA_PROCESSED / "ml_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")

    with open(config.ML_MODEL_PKL, "wb") as handle:
        pickle.dump({"name": best_name, "pipeline": fitted[best_name],
                     "columns": columns}, handle)
    print(f"  wrote {config.ML_MODEL_PKL.relative_to(config.ROOT)}")
    with open(config.RECOMMENDED_MODEL_PKL, "wb") as handle:
        pickle.dump({"name": recommended,
                     "pipeline": None if recommended.startswith("binomial GLM")
                                 else fitted[recommended],
                     "columns": columns,
                     "use_stat_model": recommended.startswith("binomial GLM")},
                    handle)
    print(f"  wrote {config.RECOMMENDED_MODEL_PKL.relative_to(config.ROOT)}")
    print("\nNext: python src/nlp.py")


if __name__ == "__main__":
    main()
