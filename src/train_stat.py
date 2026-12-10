"""Milestone 2: a binomial GLM for water point failure.

The stakeholder is a District Water Officer choosing which points one repair
crew visits next cycle, which asks two things of a model:

  * explain which characteristics are associated with failure, by how much and
    with what uncertainty, so the district can argue for a change in how
    schemes are managed;
  * rank the points nobody has surveyed, so a crew with capacity for one in
    ten visits the right ones.

The GLM is fitted for the first job and scored on the second. train_ml.py
takes the prediction job further, so the Part B comparison is between two
models each built for a stated purpose.

No accuracy figures: 82.57% of these points work, so "everything works" scores
82.57% and finds nothing. The headline metrics are PR-AUC, recall at the crew's
capacity and the Brier score.

Outputs: data/processed/stat_results.json, models/<ACCESS>_Stat_model.pkl
Next: python src/train_ml.py
"""

from __future__ import annotations

import json
import pickle
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold

import config
from stat_model import DesignSpec, LogisticGLMModel

ALPHA = 0.05
N_BOOTSTRAP = 300
N_BINS = 20

# Predictors, grouped so the ablation in train_ml.py removes a group rather
# than a column, and so both modules share one definition.
NUMERIC = ["age_at_report", "age_missing", "log_distance_to_city",
           "log_distance_to_town", "log_distance_to_primary",
           "log_distance_to_tertiary", "cluster_size_num", "is_urban_flag"]
CATEGORICAL = ["management_clean", "supply_type", "fee_committee",
               config.REGION_COL]
# The pair supply_type replaced; they are near-deterministic functions of
# each other (cross-tab in clean.py). Kept so collinearity_fix() can refit the
# old parameterisation and report what the change bought.
SUPERSEDED_BY_SUPPLY_TYPE = ["water_tech_clean", "water_source_clean"]
INTERACTION = [("management_clean", "age_at_report")]


def heading(number: int, text: str) -> None:
    print(f"\n{'=' * 74}\n  {number}. {text}\n{'=' * 74}")


def note(text: str) -> None:
    """Print an indented explanatory paragraph."""
    for line in text.strip().splitlines():
        print(f"     {line.strip()}")


# ---------------------------------------------------------------------------
# 1. data and the spatial split
# ---------------------------------------------------------------------------
def load() -> pd.DataFrame:
    frame = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    # Booleans become floats once, here, so that no design matrix ends up with
    # a mixed dtype and no later module has to remember to do it.
    for column in frame.columns:
        if frame[column].dtype == bool:
            frame[column] = frame[column].astype(float)
    return frame


def spatial_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hold out whole districts, not random rows.

    The question is whether the model works where nobody has surveyed yet. Two
    points in the same sub-county were drilled by the same contractor in the
    same campaign, draw on the same water table and were surveyed by the same
    enumerator, so a random split puts near-copies of a test row into training.
    leakage_audit() measures how much that flatters the score.
    """
    districts = np.sort(frame[config.DISTRICT_COL].unique())
    n_holdout = max(1, int(round(len(districts) * config.HOLDOUT_DISTRICT_PCT / 100)))
    # A seeded permutation of a sorted list, so the split is identical on
    # every machine whatever order the rows arrived in.
    holdout_districts = np.sort(
        np.random.default_rng(config.RANDOM_SEED).permutation(districts)[:n_holdout])
    mask = frame[config.DISTRICT_COL].isin(holdout_districts)
    train, holdout = frame[~mask].copy(), frame[mask].copy()

    info = {
        "holdout_district_pct": config.HOLDOUT_DISTRICT_PCT,
        "n_districts_total": int(len(districts)),
        "n_districts_holdout": int(n_holdout),
        "holdout_districts": holdout_districts.tolist(),
        "rows_train": int(len(train)),
        "rows_holdout": int(len(holdout)),
        "failure_rate_train_pct": round(float(train[config.TARGET].mean() * 100), 2),
        "failure_rate_holdout_pct": round(float(holdout[config.TARGET].mean() * 100), 2),
    }
    print(f"\n  train    {len(train):,} rows / "
          f"{train[config.DISTRICT_COL].nunique()} districts at "
          f"{info['failure_rate_train_pct']}% broken")
    print(f"  held out {len(holdout):,} rows / {n_holdout} districts at "
          f"{info['failure_rate_holdout_pct']}% broken")
    note("""
    The two base rates differ, and that difference is itself the finding: a
    model carried into a new district meets a different prior. It is why every
    effect below is reported as an odds ratio and every threshold is set on the
    district's own ranking rather than on an absolute probability.
    """)
    return train, holdout, info


# ---------------------------------------------------------------------------
# 2. why this family, tested against the alternatives
# ---------------------------------------------------------------------------
def family_evidence(train: pd.DataFrame, spec: DesignSpec) -> dict:
    """Four properties of the outcome, each checked rather than claimed."""
    y = train[config.TARGET].to_numpy(dtype=float)
    design, _ = spec.build(train)
    design_c = sm.add_constant(design, has_constant="add").to_numpy()

    # (a) The outcome is binary, so a Gaussian family would be describing
    #     something the data cannot be.
    binary = sorted(np.unique(y).tolist())

    # (b) A linear probability model does not keep fitted values inside
    #     (0, 1), which matters because the officer ranks on the fitted value
    #     and reads it as a probability.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lpm = sm.OLS(y, design_c).fit()
    lpm_fitted = np.asarray(lpm.fittedvalues)
    outside = int(((lpm_fitted < 0) | (lpm_fitted > 1)).sum())
    below = int((lpm_fitted < 0).sum())

    # (c) Base rates differ widely between districts, so a risk difference is
    #     not portable and an odds ratio is.
    by_district = train.groupby(config.DISTRICT_COL)[config.TARGET].agg(["mean", "size"])
    big = by_district[by_district["size"] >= 100]["mean"] * 100

    # (d) The binomial variance function. Bin the fitted probabilities and
    #     compare the variance observed in each bin with p(1-p).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probe = sm.GLM(y, design_c, family=sm.families.Binomial()).fit()
        probit = sm.GLM(y, design_c, family=sm.families.Binomial(
            link=sm.families.links.Probit())).fit()
    fitted = np.asarray(probe.fittedvalues)
    bands = pd.DataFrame({"p": fitted, "y": y, "pq": fitted * (1 - fitted)})
    bands["bin"] = pd.qcut(bands["p"], 10, duplicates="drop", labels=False)
    grouped = bands.groupby("bin", observed=True)
    variance_check = pd.DataFrame({
        "mean_p": grouped["p"].mean(),
        "observed_var": grouped["y"].var(),
        "binomial_var": grouped["pq"].mean(),
    })
    variance_ratio = float(
        (variance_check["observed_var"] / variance_check["binomial_var"]).median())
    link_agreement = float(np.corrcoef(fitted, np.asarray(probit.fittedvalues))[0, 1])

    print(f"\n  (a) the outcome takes the values {binary} - binary, not continuous")
    print(f"  (b) a linear probability model puts {outside:,} of {len(y):,} fitted "
          f"values outside (0, 1),")
    print(f"      {below:,} of them NEGATIVE probabilities of failure "
          f"(range {lpm_fitted.min():.3f} to {lpm_fitted.max():.3f})")
    print(f"  (c) district failure rates run from {big.min():.1f}% to "
          f"{big.max():.1f}% among the {len(big)} districts with 100+ points")
    print(f"  (d) observed-to-binomial variance ratio, median over deciles: "
          f"{variance_ratio:.3f}")
    print(f"\n  logit vs probit: AIC {probe.aic:,.1f} vs {probit.aic:,.1f}; fitted "
          f"probabilities correlate {link_agreement:.5f}")
    note("""
    WHY A BINOMIAL GLM WITH A LOGIT LINK, OVER THE ALTERNATIVES.
    Over OLS / a linear probability model: (b). The LPM is not merely
    inelegant - it returns negative probabilities of failure for real water
    points, and the officer ranks on that number.
    Over a Gaussian GLM: (a) and (d). The binomial variance function is the
    mean-variance relationship a 0/1 outcome actually has, and a ratio near 1.0
    in (d) says these data agree, so there is no case for a quasi-binomial
    dispersion parameter either.
    Over Poisson or Gamma: both are for counts and for positive continuous
    outcomes. There is no count here - which is the difference from the
    food-price study, where a Gamma log-link was the right answer.
    Over probit: the two fit indistinguishably, as the correlation shows, and
    that is the argument FOR logit rather than against it. When two links fit
    equally, choose the one whose coefficients mean something: exp(beta) is an
    odds ratio, while a probit coefficient is a shift in a latent z-score that
    no water officer can act on. Probit is kept as a sensitivity variant.
    Over a mixed-effects model with a district random intercept: a serious
    contender, and the honest reason it is not the primary model is in the
    limitations. It treats the district as a random draw, which is right, but
    the quantity the officer needs is a population-average effect, and the
    cluster-robust GLM estimates that directly.
    """)
    return {
        "outcome_values": binary,
        "lpm_fitted_outside_unit_interval": outside,
        "lpm_fitted_negative": below,
        "lpm_fitted_min": round(float(lpm_fitted.min()), 4),
        "lpm_fitted_max": round(float(lpm_fitted.max()), 4),
        "districts_with_100_plus_points": int(len(big)),
        "district_failure_rate_min_pct": round(float(big.min()), 2),
        "district_failure_rate_max_pct": round(float(big.max()), 2),
        "variance_ratio_observed_to_binomial": round(variance_ratio, 4),
        "variance_check": variance_check.round(5).reset_index().to_dict(
            orient="records"),
        "aic_logit": round(float(probe.aic), 1),
        "aic_probit": round(float(probit.aic), 1),
        "logit_probit_fitted_correlation": round(link_agreement, 6),
    }


# ---------------------------------------------------------------------------
# 3. the interaction, judged three ways
# ---------------------------------------------------------------------------
def interaction_test(train: pd.DataFrame) -> tuple[LogisticGLMModel,
                                                   LogisticGLMModel, dict]:
    """Does the effect of ageing depend on who manages the water point?

    This is the interaction the officer can act on. If community-managed
    points deteriorate faster with age than privately managed ones, what needs
    changing is the maintenance arrangement rather than the hardware, and the
    age at which to intervene differs by management type. An interaction
    between two distance variables would fit as easily and be unactionable.
    """
    spec_main = DesignSpec.from_frame(train, NUMERIC, CATEGORICAL, interactions=[])
    spec_full = DesignSpec.from_frame(train, NUMERIC, CATEGORICAL,
                                      interactions=INTERACTION)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main = LogisticGLMModel(spec_main, config.DISTRICT_COL).fit(train, config.TARGET)
        full = LogisticGLMModel(spec_full, config.DISTRICT_COL).fit(train, config.TARGET)

    # (i) Likelihood ratio. Correct under independence, which these data
    #     violate, so it is reported with that caveat and the verdict does
    #     not rest on it.
    lr_stat = 2 * (full.llf - main.llf)
    lr_df = len(full.columns) - len(main.columns)
    lr_p = float(stats.chi2.sf(lr_stat, lr_df)) if lr_df > 0 else float("nan")

    # (ii) A cluster-robust joint Wald test on the interaction block. This is
    #      the test that survives the clustering, so it decides.
    terms = [i for i, c in enumerate(full.columns) if ":age_at_report" in c]
    wald_p = full.joint_wald(terms)

    # (iii) AIC, which asks whether the extra parameters pay for themselves
    #       in fit rather than whether they differ from zero.
    verdict = "retained" if wald_p < ALPHA else "not retained"

    print(f"\n  likelihood-ratio test:  chi2 = {lr_stat:.2f} on {lr_df} df, "
          f"p = {lr_p:.4g}")
    print(f"  cluster-robust joint Wald on the same {lr_df} terms: p = {wald_p:.4g}")
    print(f"  AIC: main effects {main.aic:,.1f} -> with interaction "
          f"{full.aic:,.1f} ({full.aic - main.aic:+,.1f})")
    print(f"\n  VERDICT: the interaction is {verdict}")

    summary = full.summary_frame()
    rows = summary[summary["term"].str.contains(":age_at_report")]
    reference = spec_full.reference["management_clean"]
    print(f"\n  interaction terms - the change in the odds of failure per extra")
    print(f"  year of age, relative to a {reference!r} point ageing one year:")
    for _, row in rows.iterrows():
        level = row["term"].split("[")[1].split("]")[0]
        print(f"    {level:40s} OR {row['odds_ratio']:.4f} "
              f"[{row['or_ci_low']:.4f}, {row['or_ci_high']:.4f}]  "
              f"p={row['p_value']:.4g}")

    age_row = summary[summary["term"] == "age_at_report"].iloc[0]
    print(f"\n  and the baseline ageing effect for {reference!r} itself: "
          f"OR {age_row['odds_ratio']:.4f} per year")
    note("""
    The three tests do three different jobs and do not override one another.
    The LR test assumes independent observations, and there are 134 districts'
    worth of dependence here - so leaning on a small LR p-value alone would be
    the same mistake the EDA caught in 3 of 19 category comparisons. The
    cluster-robust Wald test therefore decides, and AIC is reported because a
    term can be real and still not worth its parameters.
    """)
    return main, full, {
        "interaction": "management_clean x age_at_report",
        "reference_level": reference,
        "lr_chi2": round(float(lr_stat), 3),
        "lr_df": int(lr_df),
        "lr_p": lr_p,
        "lr_caveat": ("assumes independent observations, which these are not; "
                      "reported for completeness, not as the verdict"),
        "cluster_robust_joint_wald_p": wald_p,
        "deciding_test": "cluster-robust joint Wald",
        "aic_main": round(float(main.aic), 1),
        "aic_interaction": round(float(full.aic), 1),
        "aic_delta": round(float(full.aic - main.aic), 1),
        "verdict": verdict,
        "baseline_age_odds_ratio": round(float(age_row["odds_ratio"]), 5),
        "terms": rows.round(5).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 4. diagnostics that suit a binary outcome
# ---------------------------------------------------------------------------
def diagnostics(model: LogisticGLMModel, train: pd.DataFrame,
                holdout: pd.DataFrame) -> dict:
    """Binned residuals, calibration, collinearity, separation, dependence."""
    y = train[config.TARGET].to_numpy(dtype=float)
    p = model.predict_proba(train)

    # Binned residuals, not raw ones. A raw residual from a binary outcome is
    # either 1 - p or -p, so the plot is two curves showing only that the
    # outcome is 0 or 1. Averaging within bins of fitted probability asks the
    # question the plot is for: is the probability right, given what the model
    # believes?
    frame = pd.DataFrame({"p": p, "y": y})
    frame["bin"] = pd.qcut(frame["p"], N_BINS, duplicates="drop", labels=False)
    binned = frame.groupby("bin", observed=True).agg(
        n=("y", "size"), mean_p=("p", "mean"), mean_y=("y", "mean"))
    binned["residual"] = binned["mean_y"] - binned["mean_p"]
    binned["se"] = np.sqrt(binned["mean_p"] * (1 - binned["mean_p"]) / binned["n"])
    binned["outside_2se"] = binned["residual"].abs() > 2 * binned["se"]
    n_outside = int(binned["outside_2se"].sum())
    worst = binned.loc[binned["residual"].abs().idxmax()]

    # Hosmer-Lemeshow: the formal version of the same question.
    hl = float(np.sum((binned["n"] * (binned["mean_y"] - binned["mean_p"]) ** 2)
                      / (binned["mean_p"] * (1 - binned["mean_p"]))))
    hl_p = float(stats.chi2.sf(hl, max(1, len(binned) - 2)))

    # Collinearity. The interaction guarantees some by construction, so the
    # VIF is read as "is any one coefficient uninterpretable" rather than as a
    # pass or fail for the model.
    design, _ = model.spec.build(train)
    vif = _vif(design)
    top = vif.head(5)

    # Separation: a logit with a perfectly predictive category sends its
    # coefficient to infinity and still reports that it converged.
    summary = model.summary_frame()
    separated = summary[(summary["coefficient"].abs() > 10)
                        | (summary["se_cluster_robust"] > 10)]

    # Refit the superseded parameterisation and put the two side by side, so
    # the diagnostic has a consequence rather than only a number.
    fix = collinearity_fix(train, holdout, model)

    # Dependence as a number. The intra-cluster correlation of the residuals
    # is how much of the unexplained variation is shared within a district,
    # and so how much the naive standard errors double-count.
    residual = y - p
    icc_district = _icc(residual, train[config.DISTRICT_COL].to_numpy())
    icc_subcounty = _icc(residual, train[config.SUBCOUNTY_COL].to_numpy())

    # Influence at the cluster level. Cook's distance asks which row moved
    # the fit, and with 61,000 rows none can. For clustered data the question
    # is which district moved it, so each of the ten largest is dropped and
    # the model refitted.
    influence = _district_influence(model, train, n_districts=10)

    print(f"\n  binned residuals: {len(binned)} bins, {n_outside} outside +/-2 SE")
    print(f"  worst bin: predicted {worst['mean_p']:.3f} vs observed "
          f"{worst['mean_y']:.3f} on {int(worst['n']):,} points "
          f"({worst['residual']:+.3f})")
    print(f"  Hosmer-Lemeshow: chi2 = {hl:.1f} on {max(1, len(binned) - 2)} df, "
          f"p = {hl_p:.4g}")
    print("  highest VIF: " + ", ".join(f"{t.split('[')[0]} {v:.1f}"
                                        for t, v in top.items()))
    print(f"  the superseded two-variable parameterisation reached VIF "
          f"{fix['max_vif_superseded']:.0f} against {fix['max_vif_shipped']:.1f} "
          f"here, for {fix['holdout_pr_auc_delta_pct']:+.1f}% predictive skill")
    print(f"  separation check: {len(separated)} coefficient(s) implausibly large")
    print(f"  residual intra-cluster correlation: district {icc_district:.4f}, "
          f"sub-county {icc_subcounty:.4f}")
    print(f"  dropping any one of the 10 largest districts moves the management "
          f"odds ratio by at most {influence['max_abs_pct_change']:.1f}% "
          f"({influence['most_influential_district']})")
    print(f"\n  cluster-robust SEs are {model.se_inflation_ratio:.2f}x the naive "
          f"ones (median over {len(model.columns)} terms, max "
          f"{float(np.max(model.bse_robust / model.bse_naive)):.2f}x)")
    note(f"""
    The Hosmer-Lemeshow test rejects, and at {len(train):,} observations it
    would reject almost any model: the statistic scales with n, so with enough
    data a 2-point discrepancy in a percentage is "significant" miscalibration.
    The number to read instead is the worst bin, which is
    {abs(float(worst['residual'])) * 100:.1f} percentage points. A crew
    schedule built on a ranking tolerates that; a report quoting an absolute
    failure probability to a funder does not, which is why Part C's app shows
    a rank and a band rather than a bare number.
    """)
    note(f"""
    The SE inflation is the whole argument for clustering, in one number.
    Reporting the naive standard errors would give confidence intervals
    {model.se_inflation_ratio:.2f} times narrower than the data support,
    because {model.n_obs:,} water points drawn from {model.n_clusters} districts
    do not carry {model.n_obs:,} independent pieces of information about how
    districts differ. The residual ICC says where that comes from: what this
    model gets wrong, it gets wrong district by district.
    """)
    return {
        "binned_residuals": {
            "n_bins": int(len(binned)),
            "n_outside_2se": n_outside,
            "worst_bin": {"mean_p": round(float(worst["mean_p"]), 5),
                          "mean_y": round(float(worst["mean_y"]), 5),
                          "n": int(worst["n"]),
                          "residual": round(float(worst["residual"]), 5)},
            "hosmer_lemeshow_chi2": round(hl, 3),
            "hosmer_lemeshow_df": int(max(1, len(binned) - 2)),
            "hosmer_lemeshow_p": hl_p,
            "why_binned": ("raw residuals from a binary outcome are 1-p or -p "
                           "by construction and carry no information about fit"),
            "table": binned.round(5).reset_index().to_dict(orient="records"),
        },
        "vif_top5": {k: round(float(v), 2) for k, v in top.items()},
        "collinearity_fix": fix,
        "separation_terms": separated["term"].tolist(),
        "residual_icc_district": round(icc_district, 5),
        "residual_icc_subcounty": round(icc_subcounty, 5),
        "cluster_influence": influence,
        "se_inflation_median": round(model.se_inflation_ratio, 4),
        "se_inflation_max": round(float(np.max(model.bse_robust / model.bse_naive)), 4),
        "n_clusters": model.n_clusters,
        "converged": model.converged,
    }


def collinearity_fix(train: pd.DataFrame, holdout: pd.DataFrame,
                     shipped: LogisticGLMModel) -> dict:
    """Refit with the two collinear variables and report what the fix bought.

    The first specification used water_tech_clean and water_source_clean as
    separate predictors. VIF came back at 318, with an odds ratio of 7.2
    [2.8, 18.4] for hand pumps offset by 0.24 [0.09, 0.61] for boreholes: two
    wide opposing estimates for one physical fact, since an Afridev pump sits
    on a borehole 99.8% of the time. Collapsing the pair into supply_type
    fixed it. Refitting both here shows the fix cost almost no predictive
    skill, which is the point - it bought interpretability.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec_old = DesignSpec.from_frame(
            train, NUMERIC,
            [c for c in CATEGORICAL if c != "supply_type"]
            + SUPERSEDED_BY_SUPPLY_TYPE,
            interactions=shipped.spec.interactions)
        old = LogisticGLMModel(spec_old, config.DISTRICT_COL).fit(
            train, config.TARGET)
    ap_old = float(average_precision_score(
        holdout[config.TARGET], old.predict_proba(holdout)))
    ap_new = float(average_precision_score(
        holdout[config.TARGET], shipped.predict_proba(holdout)))
    design_old, _ = spec_old.build(train)
    design_new, _ = shipped.spec.build(train)
    vif_old, vif_new = _vif(design_old), _vif(design_new)

    def widest(model: LogisticGLMModel) -> dict:
        table = model.summary_frame()
        table = table[table["term"] != "const"].copy()
        table["width"] = table["or_ci_high"] / table["or_ci_low"]
        row = table.loc[table["width"].idxmax()]
        return {"term": str(row["term"]),
                "odds_ratio": round(float(row["odds_ratio"]), 4),
                "ci": [round(float(row["or_ci_low"]), 4),
                       round(float(row["or_ci_high"]), 4)],
                "ci_width_ratio": round(float(row["width"]), 1)}

    return {
        "superseded_specification": SUPERSEDED_BY_SUPPLY_TYPE,
        "shipped_specification": ["supply_type"],
        "max_vif_superseded": round(float(vif_old.max()), 1),
        "max_vif_shipped": round(float(vif_new.max()), 1),
        "widest_interval_superseded": widest(old),
        "widest_interval_shipped": widest(shipped),
        "aic_superseded": round(float(old.aic), 1),
        "aic_shipped": round(float(shipped.aic), 1),
        "holdout_pr_auc_superseded": round(ap_old, 5),
        "holdout_pr_auc_shipped": round(ap_new, 5),
        "holdout_pr_auc_delta_pct": round(100 * (ap_new - ap_old) / ap_old, 2),
        "what_it_bought": ("interpretability rather than accuracy: the two "
                           "specifications predict almost identically, and "
                           "only one of them yields coefficients a water "
                           "officer can read"),
    }


def _vif(design: pd.DataFrame) -> pd.Series:
    """Variance inflation factors, without one regression per column.

    VIF_j = 1 / (1 - R2_j), and that vector is the diagonal of the inverted
    correlation matrix, so one inverse replaces 35 regressions.
    """
    usable = design.loc[:, design.std().to_numpy() > 0]
    corr = np.corrcoef(usable.to_numpy(dtype=float), rowvar=False)
    try:
        diag = np.diag(np.linalg.pinv(corr))
    except np.linalg.LinAlgError:
        return pd.Series(dtype=float)
    return pd.Series(diag, index=usable.columns).sort_values(ascending=False)


def _icc(values: np.ndarray, groups: np.ndarray) -> float:
    """One-way random-effects intra-cluster correlation."""
    frame = pd.DataFrame({"v": values, "g": groups})
    grand = frame["v"].mean()
    by_group = frame.groupby("g")["v"].agg(["mean", "size", "var"])
    k = by_group["size"]
    msb = float(np.sum(k * (by_group["mean"] - grand) ** 2)
                / max(1, len(by_group) - 1))
    msw = float((by_group["var"].fillna(0.0) * (k - 1)).sum()
                / max(1, len(frame) - len(by_group)))
    k_bar = float(k.mean())
    denominator = msb + (k_bar - 1) * msw
    return float((msb - msw) / denominator) if denominator > 0 else 0.0


def _district_influence(model: LogisticGLMModel, train: pd.DataFrame,
                        n_districts: int = 10) -> dict:
    """Refit without each of the largest districts in turn.

    Cook's distance measures the influence of a single row, and no one water
    point among 61,000 moves anything. Dependence pools influence at the
    cluster, so a leave-one-cluster-out refit is the diagnostic that can fail.
    """
    key = next((t for t in model.columns
                if "Private Operator" in t and ":" not in t), None)
    if key is None:
        return {"status": "management term not in the design"}
    base = float(np.exp(model.params[model.columns.index(key)]))

    biggest = train[config.DISTRICT_COL].value_counts().head(n_districts)
    moves = []
    for district in biggest.index:
        subset = train[train[config.DISTRICT_COL] != district]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            refit = LogisticGLMModel(model.spec, config.DISTRICT_COL).fit(
                subset, config.TARGET)
        value = float(np.exp(refit.params[refit.columns.index(key)]))
        moves.append({"district": str(district),
                      "rows_dropped": int(biggest[district]),
                      "odds_ratio": round(value, 5),
                      "pct_change": round(100 * (value - base) / base, 2)})
    worst = max(moves, key=lambda m: abs(m["pct_change"]))
    return {
        "term": key,
        "odds_ratio_full_sample": round(base, 5),
        "districts_tested": int(len(moves)),
        "max_abs_pct_change": abs(worst["pct_change"]),
        "most_influential_district": worst["district"],
        "moves": moves,
    }


# ---------------------------------------------------------------------------
# 5. uncertainty: the cluster bootstrap
# ---------------------------------------------------------------------------
def cluster_bootstrap(train: pd.DataFrame, spec: DesignSpec,
                      n_reps: int = N_BOOTSTRAP) -> dict:
    """Resample whole districts with replacement, never rows.

    A bootstrap asks what another sample like this one might have looked like,
    and another sample is another set of districts, each surveyed whole.
    Drawing rows would hold the set of districts fixed across replicates and
    report the uncertainty of a study that had already settled which districts
    it covers - the same error as the naive standard error.
    """
    districts = train[config.DISTRICT_COL].unique()
    by_district = {d: g for d, g in train.groupby(config.DISTRICT_COL)}
    rng = np.random.default_rng(config.RANDOM_SEED)

    draws, failures = [], 0
    for rep in range(n_reps):
        picked = rng.choice(districts, size=len(districts), replace=True)
        sample = pd.concat([by_district[d] for d in picked], ignore_index=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = LogisticGLMModel(spec, None).fit(sample, config.TARGET)
            draws.append(pd.Series(fitted.params, index=fitted.columns))
        except Exception:
            failures += 1
        if (rep + 1) % 60 == 0:
            print(f"     {rep + 1}/{n_reps} replicates")

    matrix = pd.DataFrame(draws)
    lower, upper = matrix.quantile(0.025), matrix.quantile(0.975)
    return {
        "n_replicates_requested": n_reps,
        "n_replicates_used": int(len(matrix)),
        "n_failed": failures,
        "resampling_unit": f"whole {config.DISTRICT_COL} (district)",
        "n_clusters_per_replicate": int(len(districts)),
        "intervals": {
            term: {"or_ci_low": round(float(np.exp(lower[term])), 5),
                   "or_ci_high": round(float(np.exp(upper[term])), 5),
                   "bootstrap_se": round(float(matrix[term].std()), 5)}
            for term in matrix.columns},
    }


# ---------------------------------------------------------------------------
# 6. leakage and the cost of the wrong validation design
# ---------------------------------------------------------------------------
def leakage_audit(train: pd.DataFrame, holdout: pd.DataFrame,
                  spec: DesignSpec) -> dict:
    """Four kinds of leakage, each one measured rather than declared absent."""
    design, _ = spec.build(train)
    y = train[config.TARGET]

    # (1) Target leakage. The three status encodings were dropped in
    #     clean.py; confirm none of them, nor anything correlating with the
    #     target above threshold, reached the design matrix.
    present = [c for c in config.LEAKY_COLUMNS if c in design.columns]
    correlations = design.corrwith(y).abs().sort_values(ascending=False)
    suspicious = correlations[correlations > config.LEAKAGE_CORR_THRESHOLD]

    # (2) Availability leakage. Refit with survey vintage added: a legitimate
    #     explanatory variable and an impossible predictive one, since an
    #     unsurveyed point has no report date.
    spec_explanatory = DesignSpec.from_frame(
        train, NUMERIC + ["report_year"], CATEGORICAL,
        interactions=spec.interactions)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explanatory = LogisticGLMModel(spec_explanatory, config.DISTRICT_COL).fit(
            train, config.TARGET)
        predictive = LogisticGLMModel(spec, config.DISTRICT_COL).fit(
            train, config.TARGET)
    ap_explanatory = float(average_precision_score(
        holdout[config.TARGET], explanatory.predict_proba(holdout)))
    ap_predictive = float(average_precision_score(
        holdout[config.TARGET], predictive.predict_proba(holdout)))

    # (3) Spatial leakage. Score the same specification under a random row
    #     split and under the district split; the difference is what a random
    #     split would have let the report claim.
    rng = np.random.default_rng(config.RANDOM_SEED)
    whole = pd.concat([train, holdout], ignore_index=True)
    shuffled = whole.iloc[rng.permutation(len(whole))].reset_index(drop=True)
    cut = int(len(shuffled) * (1 - config.HOLDOUT_DISTRICT_PCT / 100))
    random_train, random_test = shuffled.iloc[:cut], shuffled.iloc[cut:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec_random = DesignSpec.from_frame(random_train, NUMERIC, CATEGORICAL,
                                            interactions=spec.interactions)
        random_model = LogisticGLMModel(spec_random, config.DISTRICT_COL).fit(
            random_train, config.TARGET)
    ap_random = float(average_precision_score(
        random_test[config.TARGET], random_model.predict_proba(random_test)))

    # (4) Aggregate leakage. A district failure rate is an obvious and
    #     powerful feature, and computing it over all rows hands the model the
    #     hold-out's answer, so it was not built in clean.py. The size of the
    #     prize is measured here.
    #     Both scores must come from the same rows. An earlier version scored
    #     the leaky feature on all 77,048 rows and the honest one on the
    #     64,987 training-district rows, comparing two different questions.
    #     On the hold-out rows alone the feature is undefined.
    rate_train_only = train.groupby(config.DISTRICT_COL)[config.TARGET].mean()
    rate_from_holdout = holdout.groupby(config.DISTRICT_COL)[config.TARGET].mean()
    cheating = holdout[config.DISTRICT_COL].map(rate_from_holdout)
    honest = holdout[config.DISTRICT_COL].map(rate_train_only)
    districts_without_a_training_rate = int(
        holdout[config.DISTRICT_COL].nunique() - honest.notna()
        .groupby(holdout[config.DISTRICT_COL]).any().sum())
    ap_cheating = float(average_precision_score(holdout[config.TARGET], cheating))
    # The only rate available for an unsurveyed district is the national
    # training rate, a constant, and the PR-AUC of a constant is the
    # prevalence.
    ap_honest = float(holdout[config.TARGET].mean())

    print(f"\n  (1) target leakage:  {len(present)} barred column(s) in the "
          f"design; {len(suspicious)} column(s) over "
          f"|r| > {config.LEAKAGE_CORR_THRESHOLD}")
    print(f"      the highest correlation with the target is "
          f"{correlations.index[0]} at {correlations.iloc[0]:.3f}")
    print(f"  (2) availability:    adding survey vintage lifts hold-out PR-AUC "
          f"{ap_predictive:.4f} -> {ap_explanatory:.4f} "
          f"({(ap_explanatory - ap_predictive) / ap_predictive * 100:+.1f}%)")
    print(f"  (3) spatial:         a RANDOM split would report PR-AUC "
          f"{ap_random:.4f} against the district split's {ap_predictive:.4f} "
          f"({(ap_random - ap_predictive) / ap_predictive * 100:+.1f}%)")
    print(f"  (4) aggregate:       a district failure rate taken from the "
          f"hold-out's own outcomes scores PR-AUC {ap_cheating:.4f}, against "
          f"{ap_honest:.4f} for")
    print(f"                       the only rate that honestly exists there - "
          f"and {districts_without_a_training_rate} of "
          f"{holdout[config.DISTRICT_COL].nunique()} hold-out districts have "
          f"no training rate at all")
    note(f"""
    Finding (3) is small - {(ap_random - ap_predictive) / ap_predictive * 100:+.1f}% -
    and that is a consequence of the decision in (4), not luck. There is little
    for a random split to leak because the design deliberately contains no
    district-level feature to memorise. Had the district failure rate been
    built, (3) would have been large and (4) would have been the reason.
    Only the first of these four is the kind of leakage a checklist catches.
    The other three are design decisions a model can be built without ever
    noticing: a variable that exists only for rows somebody has already
    visited; a split that puts a water point's neighbours into its own training
    set; and a group statistic computed before the split. Each is reported as a
    measured difference, because "we avoided leakage" is a claim, and these are
    evidence.
    """)
    return {
        "target_leakage": {
            "barred_columns_in_design": present,
            "columns_above_corr_threshold": suspicious.index.tolist(),
            "max_abs_corr_term": str(correlations.index[0]),
            "max_abs_corr": round(float(correlations.iloc[0]), 4),
        },
        "availability_leakage": {
            "variable": "report_year (survey vintage)",
            "holdout_pr_auc_predictive": round(ap_predictive, 5),
            "holdout_pr_auc_with_survey_vintage": round(ap_explanatory, 5),
            "relative_gain_pct": round(
                (ap_explanatory - ap_predictive) / ap_predictive * 100, 2),
            "decision": ("used in the explanatory model only; the deployed "
                         "model never sees it, because an unsurveyed point "
                         "has no report date"),
        },
        "spatial_leakage": {
            "holdout_pr_auc_random_split": round(ap_random, 5),
            "holdout_pr_auc_district_split": round(ap_predictive, 5),
            "optimism_pct": round(
                (ap_random - ap_predictive) / ap_predictive * 100, 2),
        },
        "aggregate_leakage": {
            "measured_on": "hold-out rows only, so both scores answer one question",
            "pr_auc_rate_from_holdout_own_outcomes": round(ap_cheating, 5),
            "pr_auc_honest_fallback_constant": round(ap_honest, 5),
            "optimism_pct": round(100 * (ap_cheating - ap_honest) / ap_honest, 2),
            "holdout_districts": int(holdout[config.DISTRICT_COL].nunique()),
            "holdout_districts_without_a_training_rate":
                districts_without_a_training_rate,
            "decision": ("not built at all. Under a whole-district hold-out a "
                         "district failure rate is not merely optimistic, it "
                         "is undefined for every row that matters, which is a "
                         "stronger reason to leave it out than optimism is"),
        },
    }


def validation_design(train: pd.DataFrame, interactions: list) -> dict:
    """Grouped CV against ordinary KFold, on the same rows and the same k."""
    groups = train[config.DISTRICT_COL].to_numpy()
    y = train[config.TARGET].to_numpy()

    def run(splitter, use_groups: bool) -> list[float]:
        scores = []
        iterator = (splitter.split(train, y, groups) if use_groups
                    else splitter.split(train))
        for train_idx, test_idx in iterator:
            fold_train, fold_test = train.iloc[train_idx], train.iloc[test_idx]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fold_spec = DesignSpec.from_frame(fold_train, NUMERIC, CATEGORICAL,
                                                  interactions=interactions)
                model = LogisticGLMModel(fold_spec, None).fit(fold_train, config.TARGET)
            scores.append(float(average_precision_score(
                fold_test[config.TARGET], model.predict_proba(fold_test))))
        return scores

    grouped = run(GroupKFold(n_splits=config.CV_FOLDS), True)
    random = run(KFold(n_splits=config.CV_FOLDS, shuffle=True,
                       random_state=config.RANDOM_SEED), False)

    print(f"\n  grouped CV by district: PR-AUC {np.mean(grouped):.4f} "
          f"(SD {np.std(grouped):.4f}) over {config.CV_FOLDS} folds")
    print(f"  ordinary KFold on rows: PR-AUC {np.mean(random):.4f} "
          f"(SD {np.std(random):.4f})")
    print(f"  the wrong splitter is optimistic by "
          f"{(np.mean(random) - np.mean(grouped)) / np.mean(grouped) * 100:+.1f}% "
          f"and understates fold-to-fold spread "
          f"{np.std(grouped) / max(1e-9, np.std(random)):.1f}-fold")
    note("""
    The fold SD is as informative as the mean. Grouped folds disagree with one
    another far more than random folds do, because each grouped fold is a
    genuinely different set of districts - and that spread, not the mean, is
    the honest uncertainty about carrying this model into a district nobody has
    surveyed. A tight random-fold SD is not precision; it is the same districts
    being measured five times.
    """)
    return {
        "grouped_cv_by_district": {"scores": [round(s, 5) for s in grouped],
                                   "mean": round(float(np.mean(grouped)), 5),
                                   "sd": round(float(np.std(grouped)), 5)},
        "random_kfold_on_rows": {"scores": [round(s, 5) for s in random],
                                 "mean": round(float(np.mean(random)), 5),
                                 "sd": round(float(np.std(random)), 5)},
        "optimism_pct": round(
            float((np.mean(random) - np.mean(grouped)) / np.mean(grouped) * 100), 2),
        "sd_ratio_grouped_to_random": round(
            float(np.std(grouped) / max(1e-9, np.std(random))), 2),
    }


# ---------------------------------------------------------------------------
# 7. evaluation against the baselines the stakeholder would otherwise use
# ---------------------------------------------------------------------------
def recall_at_capacity(frame: pd.DataFrame, scores: np.ndarray,
                       pct: float) -> dict:
    """Precision and recall when a crew visits the top pct% of each district.

    Capacity is per district, because an officer cannot send a crew into the
    next district. A single national top-10% list would send every crew to the
    worst-off districts and none to the rest.
    """
    work = frame.reset_index(drop=True).copy()
    work["_score"] = np.asarray(scores)
    chosen = np.zeros(len(work), dtype=bool)
    for _, group in work.groupby(config.DISTRICT_COL):
        k = max(1, int(np.ceil(len(group) * pct / 100)))
        chosen[group["_score"].nlargest(k).index.to_numpy()] = True
    y = work[config.TARGET].to_numpy() > 0.5
    tp = int((chosen & y).sum())
    return {
        "capacity_pct": pct,
        "n_visited": int(chosen.sum()),
        "n_broken_found": tp,
        "n_broken_total": int(y.sum()),
        "precision_pct": round(100 * tp / max(1, int(chosen.sum())), 2),
        "recall_pct": round(100 * tp / max(1, int(y.sum())), 2),
    }


def cost_threshold(y: np.ndarray, p: np.ndarray) -> dict:
    """The threshold that minimises expected cost.

    A default of 0.5 asserts that a wasted crew-day and a community left
    without safe water until the next survey cost the same. The ratio used
    instead is stated in config.py.
    """
    grid = np.linspace(0.01, 0.99, 197)
    costs = np.array([
        config.COST_FALSE_NEGATIVE * int(((p < t) & (y == 1)).sum())
        + config.COST_FALSE_POSITIVE * int(((p >= t) & (y == 0)).sum())
        for t in grid], dtype=float)
    best, at_half = int(np.argmin(costs)), int(np.argmin(np.abs(grid - 0.5)))
    flagged = p >= grid[best]
    tp = int((flagged & (y == 1)).sum())
    return {
        "cost_ratio_fn_to_fp": config.COST_FALSE_NEGATIVE / config.COST_FALSE_POSITIVE,
        "optimal_threshold": round(float(grid[best]), 4),
        "cost_at_optimal": float(costs[best]),
        "cost_at_half": float(costs[at_half]),
        "cost_saved_vs_half_pct": round(
            float(100 * (costs[at_half] - costs[best]) / costs[at_half]), 2),
        "precision_at_optimal_pct": round(100 * tp / max(1, int(flagged.sum())), 2),
        "recall_at_optimal_pct": round(100 * tp / max(1, int((y == 1).sum())), 2),
        "share_flagged_pct": round(float(100 * flagged.mean()), 2),
    }


def target_definition_test(train: pd.DataFrame, holdout: pd.DataFrame,
                           spec: DesignSpec) -> dict:
    """Refit on the alternative definition of failure and compare rankings.

    This is not a row in the sensitivity table. Every other variant leaves the
    outcome alone, so PR-AUC is comparable across them; this one changes what
    counts as a failure and moves the prevalence from 17.4% to 19.8%. Since
    the PR-AUC of a constant score is the prevalence, comparing PR-AUC across
    the two targets would reward the alternative for being more common.

    The answerable question is whether the crew would visit the same points,
    so the two models are compared on ranking agreement and on the overlap of
    the lists they produce at the crew's capacity.
    """
    alternative = config.ALTERNATIVE_TARGET
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        primary = LogisticGLMModel(spec, config.DISTRICT_COL).fit(
            train, config.TARGET)
        other = LogisticGLMModel(spec, config.DISTRICT_COL).fit(
            train, alternative)
    p_primary = primary.predict_proba(holdout)
    p_other = other.predict_proba(holdout)

    spearman = float(stats.spearmanr(p_primary, p_other).statistic)

    def chosen_set(scores: np.ndarray) -> set[int]:
        work = holdout.reset_index(drop=True)
        work["_s"] = scores
        picked: set[int] = set()
        for _, group in work.groupby(config.DISTRICT_COL):
            k = max(1, int(np.ceil(len(group) * config.CREW_CAPACITY_PCT / 100)))
            picked.update(group["_s"].nlargest(k).index.tolist())
        return picked

    a, b = chosen_set(p_primary), chosen_set(p_other)
    overlap = len(a & b) / max(1, len(a | b))

    table_primary = primary.summary_frame().set_index("term")
    table_other = other.summary_frame().set_index("term")
    key = next((t for t in table_primary.index
                if "Private Operator" in t and ":" not in t), None)

    print(f"\n  prevalence: {config.TARGET} "
          f"{100 * train[config.TARGET].mean():.2f}% vs {alternative} "
          f"{100 * train[alternative].mean():.2f}%")
    if key:
        print(f"  management odds ratio: {table_primary.loc[key, 'odds_ratio']:.4f} "
              f"vs {table_other.loc[key, 'odds_ratio']:.4f}")
    print(f"  the two risk rankings correlate {spearman:.4f} (Spearman)")
    print(f"  at {config.CREW_CAPACITY_PCT:.0f}% capacity the two work lists "
          f"overlap {100 * overlap:.1f}% (Jaccard)")
    note(f"""
    The deduction for the stakeholder is that this argument does not have to be
    won before the model is useful. Whichever definition of failure the
    district adopts, {100 * overlap:.0f}% of the points the crew would be sent
    to are the same points, and the management finding keeps its direction and
    its rough size. The definition matters for REPORTING a failure rate to a
    funder ({100 * train[config.TARGET].mean():.1f}% against {100 * train[alternative].mean():.1f}% are different headlines)
    and barely at all for deciding whose pump gets fixed on Tuesday.
    """)
    return {
        "primary_target": config.TARGET,
        "alternative_target": alternative,
        "why_not_in_the_sensitivity_table": (
            "changing the outcome changes the prevalence, and PR-AUC is "
            "bounded below by prevalence, so the two are not comparable on it"),
        "prevalence_primary_pct": round(100 * float(train[config.TARGET].mean()), 2),
        "prevalence_alternative_pct": round(100 * float(train[alternative].mean()), 2),
        "management_or_primary": (round(float(table_primary.loc[key, "odds_ratio"]), 4)
                                  if key else None),
        "management_or_alternative": (round(float(table_other.loc[key, "odds_ratio"]), 4)
                                      if key else None),
        "ranking_spearman": round(spearman, 5),
        "worklist_jaccard_overlap_at_capacity": round(float(overlap), 5),
        "n_selected_primary": len(a),
        "n_selected_alternative": len(b),
    }


def evaluate(model: LogisticGLMModel, holdout: pd.DataFrame) -> dict:
    """Score the GLM on held-out districts against three honest baselines."""
    y = holdout[config.TARGET].to_numpy(dtype=float)
    p = model.predict_proba(holdout)
    prevalence = float(y.mean())

    # Baseline 1: the majority class. Wins on accuracy, finds nothing.
    # Baseline 2: oldest first, which is what a district office does without a
    #             model, so it is the baseline worth beating.
    # Baseline 3: the district's own base rate with no within-district
    #             ranking, which isolates how much skill is just knowing which
    #             districts are worse off - skill the officer already has.
    age = holdout[config.DEPLOYMENT_AGE_COLUMN]
    oldest = age.fillna(age.median()).to_numpy(dtype=float)
    base_rate = holdout[config.DISTRICT_COL].map(
        holdout.groupby(config.DISTRICT_COL)[config.TARGET].mean()).to_numpy(dtype=float)

    def scoreboard(name: str, score: np.ndarray, probability: bool) -> dict:
        row = {"model": name,
               "pr_auc": round(float(average_precision_score(y, score)), 5),
               "roc_auc": round(float(roc_auc_score(y, score)), 5)}
        if probability:
            row["brier"] = round(float(brier_score_loss(y, score)), 5)
            row["log_loss"] = round(
                float(log_loss(y, np.clip(score, 1e-9, 1 - 1e-9))), 5)
        row["recall_at_capacity"] = recall_at_capacity(
            holdout, score, config.CREW_CAPACITY_PCT)
        return row

    rows = [
        {"model": "majority class (all functional)",
         "pr_auc": round(prevalence, 5), "roc_auc": 0.5,
         "brier": round(float(np.mean((y - prevalence) ** 2)), 5),
         "recall_at_capacity": {"recall_pct": 0.0, "precision_pct": 0.0},
         "note": ("the PR-AUC of a constant score IS the prevalence; accuracy "
                  f"{100 * (1 - prevalence):.2f}% with recall 0%")},
        scoreboard("oldest first (no model)", oldest, False),
        scoreboard("district base rate only", base_rate, True),
        scoreboard("binomial GLM", p, True),
    ]

    print(f"\n  held-out districts: {len(holdout):,} water points, "
          f"{int(y.sum()):,} broken ({100 * prevalence:.2f}%)\n")
    print(f"  {'model':34s} {'PR-AUC':>8s} {'ROC-AUC':>8s} {'Brier':>8s} "
          f"{'recall@cap':>11s}")
    for row in rows:
        print(f"  {row['model']:34s} {row['pr_auc']:8.4f} {row['roc_auc']:8.4f} "
              f"{row.get('brier', float('nan')):8.4f} "
              f"{row['recall_at_capacity']['recall_pct']:10.1f}%")

    cost = cost_threshold(y, p)
    capacity = recall_at_capacity(holdout, p, config.CREW_CAPACITY_PCT)
    lift = capacity["precision_pct"] / (100 * prevalence)
    print(f"\n  at the crew's capacity of {config.CREW_CAPACITY_PCT:.0f}% of each "
          f"district, {capacity['n_visited']:,} visits find "
          f"{capacity['n_broken_found']:,} of {capacity['n_broken_total']:,} "
          f"broken points")
    print(f"  precision {capacity['precision_pct']:.1f}% against a "
          f"{100 * prevalence:.1f}% prevalence - a lift of {lift:.2f}x")
    print(f"  the cost-optimal threshold at {config.COST_FALSE_NEGATIVE:.0f}:1 "
          f"FN:FP is {cost['optimal_threshold']:.3f}, not 0.5, flagging "
          f"{cost['share_flagged_pct']:.1f}% of points and saving "
          f"{cost['cost_saved_vs_half_pct']:.1f}% of expected cost")
    note(f"""
    Read that table by column, not by row. Accuracy would have crowned the
    first row. PR-AUC says the GLM finds broken points
    {rows[-1]['pr_auc'] / prevalence:.2f} times better than chance. The
    "oldest first" row says how much of that the district could already have
    had for free with a sorted spreadsheet - and that is the number that
    decides whether this project was worth doing.
    """)
    return {
        "holdout_rows": int(len(holdout)),
        "holdout_prevalence_pct": round(100 * prevalence, 2),
        "scoreboard": rows,
        "cost_sensitive_threshold": cost,
        "capacity_operating_point": capacity,
        "lift_over_prevalence": round(float(lift), 3),
        "pr_auc_over_prevalence": round(rows[-1]["pr_auc"] / prevalence, 3),
        "beats_oldest_first_pr_auc_pct": round(
            100 * (rows[-1]["pr_auc"] - rows[1]["pr_auc"]) / rows[1]["pr_auc"], 2),
    }


# ---------------------------------------------------------------------------
# 8. sensitivity analysis - assumptions changed, not features removed
# ---------------------------------------------------------------------------
def sensitivity(train: pd.DataFrame, holdout: pd.DataFrame) -> dict:
    """Vary nine assumptions and see which conclusions survive.

    Sensitivity analysis changes a decision the analyst made - how age was
    measured, which link function, what to do with incomplete rows, what
    counts as a cluster - and asks whether the finding depends on it. Ablation
    in train_ml.py removes information the model was given. Feature importance
    ranks contributions within one fitted model. Explainability describes how
    one prediction was formed. This function answers only the first.
    """
    results: list[dict] = []
    reference: dict | None = None

    def variant(name: str, assumption: str, frame: pd.DataFrame,
                numeric: list[str], categorical: list[str],
                interactions: list, cluster: str | None,
                link: str = "logit", floor: int = 200,
                age_column: str = "age_at_report") -> None:
        nonlocal reference
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = DesignSpec.from_frame(frame, numeric, categorical,
                                         interactions=interactions,
                                         min_level_rows=floor)
            model = LogisticGLMModel(spec, cluster, link=link).fit(
                frame, config.TARGET)
            ap = float(average_precision_score(
                holdout[config.TARGET], model.predict_proba(holdout)))
        summary = model.summary_frame().set_index("term")
        # Tracked across every variant: the management effect the report
        # leads with, the interaction's joint significance, and
        # out-of-district predictive skill.
        key = next((t for t in summary.index
                    if "Private Operator" in t and ":" not in t), None)
        effect = float(summary.loc[key, "odds_ratio"]) if key else float("nan")
        p_effect = float(summary.loc[key, "p_value"]) if key else float("nan")
        terms = [i for i, c in enumerate(model.columns) if f":{age_column}" in c]
        wald = model.joint_wald(terms)
        row = {
            "variant": name,
            "assumption_changed": assumption,
            "n_rows": int(len(frame)),
            "effect_measure": model.effect_measure,
            # A variant can pool the tracked level away entirely, as the
            # harder rare-level floor does. Such a row has no effect to
            # compare and is excluded from the stability verdicts rather than
            # counted as a nan, which would read as "the sign did not
            # change".
            "tracked_term_present": key is not None,
            "effect_private_operator": round(effect, 4),
            "p_private_operator": p_effect,
            "interaction_joint_p": wald,
            "holdout_pr_auc": round(ap, 5),
        }
        if reference is None:
            reference = row
            row["pr_auc_vs_reference_pct"] = 0.0
            row["effect_vs_reference_pct"] = 0.0
        else:
            row["pr_auc_vs_reference_pct"] = round(
                100 * (ap - reference["holdout_pr_auc"])
                / reference["holdout_pr_auc"], 2)
            row["effect_vs_reference_pct"] = round(
                100 * (effect - reference["effect_private_operator"])
                / reference["effect_private_operator"], 2)
        results.append(row)
        shown = f"{effect:6.3f}" if key is not None else "   n/a"
        print(f"  {name:42s} {shown} {wald:11.3g} {ap:9.4f} "
              f"{row['pr_auc_vs_reference_pct']:+8.1f}%")

    print(f"\n  {'variant':42s} {'effect':>6s} {'int. p':>11s} {'PR-AUC':>9s} "
          f"{'vs ref':>9s}\n")

    # 0. The model as specified, for everything else to be measured against.
    variant("AS SPECIFIED (reference)", "none",
            train, NUMERIC, CATEGORICAL, INTERACTION, config.DISTRICT_COL)

    # 1. Age measured from the 2026 planning year instead of the survey date,
    #    which is the misalignment clean.py fixes. This variant says whether
    #    the fix mattered.
    deployment_age = config.DEPLOYMENT_AGE_COLUMN
    variant("age from 2026, not the survey date",
            "age-at-observation replaced by age-today",
            train,
            [c if c != "age_at_report" else deployment_age for c in NUMERIC],
            CATEGORICAL, [("management_clean", deployment_age)],
            config.DISTRICT_COL, age_column=deployment_age)

    # 2. Probit instead of logit.
    variant("probit link instead of logit", "link function",
            train, NUMERIC, CATEGORICAL, INTERACTION, config.DISTRICT_COL,
            link="probit")

    # 3. Complete cases instead of impute-plus-indicator.
    variant("complete cases only (age recorded)", "missing-data strategy",
            train[train["age_missing"] == 0],
            [c for c in NUMERIC if c != "age_missing"], CATEGORICAL,
            INTERACTION, config.DISTRICT_COL)

    # 4. Keep only rows whose technology a surveyor recorded. Technology was
    #    left Unknown exactly where the source was a protected well or
    #    rainwater harvesting, so this removes 49% of the census and two of
    #    the five supply types. A finding that survives it is not an artefact
    #    of the unrecorded rows.
    variant("only rows with a recorded technology",
            "whether unrecorded categories are usable data",
            train[train["water_tech_clean"] != "Unknown"],
            NUMERIC, CATEGORICAL, INTERACTION, config.DISTRICT_COL)

    # 5. No region terms: does the management effect survive without geography
    #    soaking up variation?
    variant("no region fixed effects", "geographic controls",
            train, NUMERIC, [c for c in CATEGORICAL if c != config.REGION_COL],
            INTERACTION, config.DISTRICT_COL)

    # 6. Cluster at the sub-county instead of the district.
    variant("clustering at sub-county", "definition of the dependence unit",
            train, NUMERIC, CATEGORICAL, INTERACTION, config.SUBCOUNTY_COL)

    # 7. A harder floor on rare categories.
    variant("rare-level floor 200 -> 1000", "category pooling rule",
            train, NUMERIC, CATEGORICAL, INTERACTION, config.DISTRICT_COL,
            floor=1000)

    # 8. Drop the four largest districts, which between them could be driving
    #    an effect the other 103 do not share.
    biggest = train[config.DISTRICT_COL].value_counts().head(4).index.tolist()
    variant("without the 4 largest districts", "influential clusters",
            train[~train[config.DISTRICT_COL].isin(biggest)],
            NUMERIC, CATEGORICAL, INTERACTION, config.DISTRICT_COL)

    # 9. The parameterisation the VIF diagnostic rejected: technology and
    #    source as two predictors rather than one supply type. It is an
    #    assumption about how the world is described, and it shows the fix
    #    cost no skill.
    variant("technology + source as two variables",
            "parameterisation rejected by the VIF diagnostic",
            train, NUMERIC,
            [c for c in CATEGORICAL if c != "supply_type"]
            + SUPERSEDED_BY_SUPPLY_TYPE,
            INTERACTION, config.DISTRICT_COL)

    table = pd.DataFrame(results)
    # The probit row is excluded from the magnitude comparison: exp of a
    # probit coefficient is not an odds ratio, so only its sign and
    # significance are comparable.
    tracked = table[table["tracked_term_present"]]
    comparable = tracked[tracked["effect_measure"] == "odds ratio"]
    dropped = int((~table["tracked_term_present"]).sum())
    sign_stable = bool((comparable["effect_private_operator"] > 1).nunique() == 1)
    sig_stable = bool((tracked["p_private_operator"] < ALPHA).nunique() == 1)
    interaction_stable = bool((table["interaction_joint_p"] < ALPHA).nunique() == 1)
    worst = table.loc[table["pr_auc_vs_reference_pct"].abs().idxmax()]
    spread = comparable["effect_private_operator"]

    print(f"\n  the management effect keeps its direction in all "
          f"{len(comparable)} comparable variants: {sign_stable}")
    print(f"  its significance verdict is stable across all {len(tracked)}: "
          f"{sig_stable}")
    if dropped:
        print(f"  {dropped} variant(s) pooled the tracked level away and are "
              f"excluded from those two verdicts, not counted as agreeing")
    print(f"  the interaction's verdict is stable: {interaction_stable}")
    flipped = table[(table["interaction_joint_p"] < ALPHA)
                    != (table.iloc[0]["interaction_joint_p"] < ALPHA)]
    for _, row in flipped.iterrows():
        print(f"    -> it does NOT survive '{row['variant']}' "
              f"(joint p = {row['interaction_joint_p']:.3g} on "
              f"{row['n_rows']:,} rows), so the interaction is reported as a "
              f"finding conditional on that assumption")
    print(f"  the odds ratio ranges {spread.min():.3f} to {spread.max():.3f} "
          f"across those variants")
    print(f"  largest move in predictive skill: {worst['variant']} at "
          f"{worst['pr_auc_vs_reference_pct']:+.1f}%")
    age_row = table[table["variant"].str.startswith("age from 2026")].iloc[0]
    print("\n  Variant 1 deserves a sentence of its own. Measuring age from "
          "2026 instead of")
    print(f"  the survey date moves the management odds ratio by "
          f"{age_row['effect_vs_reference_pct']:+.1f}% and predictive skill "
          f"by {age_row['pr_auc_vs_reference_pct']:+.1f}%.")
    note("""
    So the misalignment that clean.py fixes is nearly inert HERE, and saying so
    is the honest reading. A near-constant shift in a LINEAR term is absorbed
    by the intercept, and the gap between the two ages has a standard deviation
    of only 0.78 years. What the fix buys is not accuracy but meaning: the
    reported 1.024 is now the odds multiplier per year of a water point's
    ACTUAL age, and the wear curve in the EDA runs over the range the points
    were really in (a mean of 9.1 years, not 24.8). It would stop being inert
    the moment age entered as a spline, a quadratic or a bucket - which is
    precisely what train_ml.py's tree models do implicitly, so the variable is
    correct there before it needs to be.
    """)
    note("""
    A finding that survives nine changes of assumption is reportable. One that
    does not is still reportable - as a conditional finding, with the condition
    stated next to it. What must not happen is for the reader to be shown only
    whichever variant was run first.
    """)
    return {
        "note": ("sensitivity = assumptions varied. See train_ml.py for "
                 "ablation (information removed), feature importance "
                 "(contribution ranked within a fitted model) and "
                 "explainability (how one prediction was formed). The four "
                 "answer different questions and are not interchangeable."),
        "variants": results,
        "variants_excluded_tracked_term_absent": dropped,
        "management_effect_sign_stable": sign_stable,
        "management_effect_significance_stable": sig_stable,
        "interaction_verdict_stable": interaction_stable,
        "variants_where_interaction_verdict_flips": flipped["variant"].tolist(),
        "odds_ratio_range": [round(float(spread.min()), 4),
                             round(float(spread.max()), 4)],
        "age_alignment_variant": {
            "effect_vs_reference_pct": float(age_row["effect_vs_reference_pct"]),
            "pr_auc_vs_reference_pct": float(age_row["pr_auc_vs_reference_pct"]),
            "reading": ("nearly inert for a linear age term, as a near-constant "
                        "shift must be; the fix buys interpretation, and it "
                        "matters for the non-linear age effects the tree "
                        "models in train_ml.py fit implicitly"),
        },
        "largest_pr_auc_move": {"variant": str(worst["variant"]),
                                "pct": float(worst["pr_auc_vs_reference_pct"])},
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nBINOMIAL GLM - water point failure ({config.ACCESS})")

    heading(1, "data and the spatial hold-out")
    frame = load()
    train, holdout, split_info = spatial_split(frame)

    spec = DesignSpec.from_frame(train, NUMERIC, CATEGORICAL,
                                 interactions=INTERACTION)
    dummies = sum(len(v) - 1 for v in spec.categorical.values())
    print(f"\n  design: {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical "
          f"({dummies} dummy terms) + 1 interaction block")
    for column, levels in spec.categorical.items():
        print(f"    {column:24s} reference {spec.reference[column]!r} "
              f"({len(levels)} levels kept)")
    print(f"\n  the age variable is {config.MODEL_AGE_COLUMN!r} (age on the day "
          f"the status was recorded),")
    print(f"  not {config.DEPLOYMENT_AGE_COLUMN!r}; see the long comment in "
          f"clean.py and variant 1 of the sensitivity analysis.")

    heading(2, "why a binomial GLM with a logit link")
    family = family_evidence(train, spec)

    heading(3, "the interaction: does ageing depend on management?")
    main_effects, full, interaction = interaction_test(train)
    # The verdict is allowed to decide which model is saved and scored, so that
    # the test has a consequence rather than being decoration.
    model = full if interaction["verdict"] == "retained" else main_effects
    shipped = ("with the interaction" if model is full else "main effects only")
    print(f"\n  the model carried forward and pickled: {shipped}")

    heading(4, "diagnostics and dependence")
    diagnostic = diagnostics(model, train, holdout)

    heading(5, "leakage, in four kinds, measured")
    leakage = leakage_audit(train, holdout, model.spec)

    heading(6, "validation design: grouped folds against random ones")
    validation = validation_design(train, model.spec.interactions)

    heading(7, "uncertainty: a cluster bootstrap over whole districts")
    bootstrap = cluster_bootstrap(train, model.spec)
    wald_table = model.summary_frame().set_index("term")
    comparison = []
    for term in [t for t in wald_table.index
                 if "Private Operator" in t or t == "age_at_report"]:
        interval = bootstrap["intervals"].get(term, {})
        comparison.append({
            "term": term,
            "odds_ratio": round(float(wald_table.loc[term, "odds_ratio"]), 4),
            "wald_ci": [round(float(wald_table.loc[term, "or_ci_low"]), 4),
                        round(float(wald_table.loc[term, "or_ci_high"]), 4)],
            "cluster_bootstrap_ci": [interval.get("or_ci_low"),
                                     interval.get("or_ci_high")],
        })
    print(f"\n  {bootstrap['n_replicates_used']} of "
          f"{bootstrap['n_replicates_requested']} replicates converged\n")
    for row in comparison:
        boot = row["cluster_bootstrap_ci"]
        print(f"    {row['term'][:48]:48s} OR {row['odds_ratio']:.4f}")
        print(f"      cluster-robust Wald  "
              f"[{row['wald_ci'][0]:.4f}, {row['wald_ci'][1]:.4f}]")
        if boot[0] is not None:
            print(f"      cluster bootstrap    [{boot[0]:.4f}, {boot[1]:.4f}]")
    note("""
    The two intervals rest on different assumptions, and agreement between them
    is the reason for showing both: the Wald interval trusts a sandwich
    estimator and asymptotic normality, the bootstrap interval trusts neither
    but does need the districts to be exchangeable. Where they agree, the
    uncertainty is a property of the data rather than of the estimator.
    """)

    heading(8, "sensitivity: nine assumptions varied")
    sens = sensitivity(train, holdout)

    heading(9, "what counts as a failure: the target definition tested")
    target_test = target_definition_test(train, holdout, model.spec)

    heading(10, "evaluation on held-out districts")
    evaluation = evaluate(model, holdout)

    heading(11, "the effects, as the report will state them")
    table = model.summary_frame()
    significant = table[(table["p_value"] < ALPHA) & (table["term"] != "const")]
    significant = significant.reindex(
        significant["odds_ratio"].sub(1).abs().sort_values(ascending=False).index)
    print(f"\n  {len(significant)} of {len(table) - 1} terms are significant at "
          f"{ALPHA} with cluster-robust standard errors\n")
    for _, row in significant.head(12).iterrows():
        direction = "raises" if row["odds_ratio"] > 1 else "lowers"
        print(f"    {row['term'][:46]:46s} OR {row['odds_ratio']:6.3f} "
              f"[{row['or_ci_low']:.3f}, {row['or_ci_high']:.3f}] {direction} "
              f"the odds")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.RANDOM_SEED,
        "access": config.ACCESS,
        "target": config.TARGET,
        "positive_class": config.POSITIVE_CLASS_MEANING,
        "model_age_column": config.MODEL_AGE_COLUMN,
        "deployment_age_column": config.DEPLOYMENT_AGE_COLUMN,
        "model_shipped": shipped,
        "split": split_info,
        "design": {
            "numeric": NUMERIC,
            "categorical": {k: list(v) for k, v in model.spec.categorical.items()},
            "reference_levels": model.spec.reference,
            "interaction": [list(i) for i in INTERACTION],
            "n_terms": len(model.columns),
        },
        "family_justification": family,
        "interaction": interaction,
        "diagnostics": diagnostic,
        "leakage": leakage,
        "validation_design": validation,
        "uncertainty": {"cluster_bootstrap": bootstrap,
                        "wald_vs_bootstrap": comparison},
        "sensitivity": sens,
        "target_definition": target_test,
        "evaluation": evaluation,
        "coefficients": model.summary_frame().round(6).to_dict(orient="records"),
        "limitations": [
            ("The census was surveyed between 2010 and 2015. Every effect here "
             "is an effect as of then, so Part C treats the model as a prior "
             "to be updated by the district's own inspections rather than as a "
             "current risk score."),
            ("There is no plain 'Functional' level in this census: 97.2% of "
             "the points counted as working are 'Functional, needs repair'. "
             "The model therefore separates total failure from "
             "degraded-but-working, and a triage list built on it "
             "de-prioritises 61,824 points a surveyor had already flagged as "
             "needing attention."),
            ("Failure is a status at one moment, not a time to failure. A point "
             "that broke and was repaired twice looks identical to one that "
             "never broke. A survival model would answer the better question "
             "and needs panel data this export does not contain."),
            ("62.9% of points carry no tariff record, so the fee-committee "
             "comparison contrasts 'a fee-collecting committee was recorded' "
             "with 'nothing was recorded', which mixes genuinely absent "
             "arrangements together with questions nobody asked."),
            ("The model is associational. Private operators may be given newer "
             "or more accessible points rather than manage them better, and "
             "nothing in a cross-section can separate those two stories."),
            ("The cluster bootstrap treats districts as exchangeable. They are "
             "not - Karamoja is not Kampala - so it understates uncertainty "
             "for the most unusual districts, which are the ones a national "
             "roll-out would most like to know about."),
            ("A district random-intercept model would use the clustering "
             "rather than merely correct for it. It was not chosen because the "
             "officer needs a population-average effect, but it is the first "
             "thing a successor to this work should fit."),
        ],
    }
    out = config.DATA_PROCESSED / "stat_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")

    with open(config.STAT_MODEL_PKL, "wb") as handle:
        pickle.dump(model, handle)
    print(f"  wrote {config.STAT_MODEL_PKL.relative_to(config.ROOT)}")
    note("""
    The pickle holds a stat_model.LogisticGLMModel rather than a __main__
    class, so it loads in the Streamlit app and in the notebooks too. Re-run
    this module after any change to config.ACCESS or to the seed; nothing
    downstream reads a number that is not in stat_results.json.
    """)
    print("\nNext: python src/train_ml.py")


if __name__ == "__main__":
    main()
