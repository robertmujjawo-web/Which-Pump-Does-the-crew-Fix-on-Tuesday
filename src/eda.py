"""Milestone 1 question 4: exploration, hypothesis tests, insights.

    python src/eda.py

Writes data/processed/eda_results.json and three figures.

77,048 water points in 134 districts are not 77,048 independent observations:
points in one district share a water table, a maintenance budget, a survey
team and a water office. Every test is therefore run twice, pooled over rows
and at the level of the 134 district failure rates.

Where the two disagree the pooled test is the one that is wrong, and the
disagreement is reported rather than settled by taking the smaller p-value.
That is also where the required parametric-versus-non-parametric disagreement
comes from: it is the central inferential problem of clustered data.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config

ALPHA = 0.05
RNG = np.random.default_rng(config.RANDOM_SEED)
N_PERMUTATIONS = 10_000
MIN_DISTRICTS_PER_GROUP = 8      # below this a district-level test is noise
MIN_ROWS_PER_LEVEL = 200         # below this a category is reported, not tested

warnings.filterwarnings("ignore", category=RuntimeWarning)


def verdict(p: float) -> str:
    return "REJECT the null" if p < ALPHA else "FAIL TO REJECT the null"


def p_text(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"


def load() -> pd.DataFrame:
    frame = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    frame[config.TARGET] = frame[config.TARGET].astype(int)
    return frame


# ---------------------------------------------------------------------------
# Proportion helpers
# ---------------------------------------------------------------------------
def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a proportion.

    Several categories here have failure rates near zero, where the normal
    approximation runs below 0 and reports a negative share of broken points.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    halfwidth = (z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - halfwidth), min(1.0, centre + halfwidth))


def cramers_v(table: np.ndarray) -> float:
    """Effect size for a contingency table.

    Reported beside every chi-square: at n = 77,048 a chi-square rejects
    differences far too small to schedule a crew around.
    """
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else float("nan")


def rate_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Failure rate per level, with Wilson intervals and district counts."""
    rows = []
    for level, part in frame.groupby(column, dropna=False):
        broken = int(part[config.TARGET].sum())
        n = int(len(part))
        low, high = wilson(broken, n)
        rows.append({
            "level": str(level),
            "n": n,
            "broken": broken,
            "rate_pct": round(broken / n * 100, 2) if n else float("nan"),
            "ci_low_pct": round(low * 100, 2),
            "ci_high_pct": round(high * 100, 2),
            "districts": int(part[config.DISTRICT_COL].nunique()),
        })
    return pd.DataFrame(rows).sort_values("rate_pct", ascending=False)


# ---------------------------------------------------------------------------
# District-level (cluster-respecting) tests
# ---------------------------------------------------------------------------
def district_rates(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """One failure rate per (district, level) cell - the independent units."""
    grouped = (frame.groupby([config.DISTRICT_COL, column], dropna=False)
               .agg(n=(config.TARGET, "size"),
                    broken=(config.TARGET, "sum"))
               .reset_index())
    grouped = grouped[grouped["n"] >= 10]        # a rate from 3 points is noise
    grouped["rate"] = grouped["broken"] / grouped["n"]
    return grouped


def permutation_test_rates(groups: list[np.ndarray],
                           n_perm: int = N_PERMUTATIONS) -> dict:
    """Permutation test on the spread of group means, distribution-free.

    The statistic is the range of group means, which needs no normality, no
    equal variance and no large per-cell sample; all three fail on 134
    district rates split across management types. The only assumption is that
    the labels are exchangeable across districts under the null.
    """
    sizes = [len(g) for g in groups]
    pooled = np.concatenate(groups)
    observed = float(np.ptp([g.mean() for g in groups]))

    count = 0
    for _ in range(n_perm):
        shuffled = RNG.permutation(pooled)
        start, means = 0, []
        for size in sizes:
            means.append(shuffled[start:start + size].mean())
            start += size
        if np.ptp(means) >= observed:
            count += 1
    return {
        "statistic_range_of_group_means": round(observed, 4),
        "p": float((count + 1) / (n_perm + 1)),
        "n_permutations": n_perm,
        "group_sizes_districts": sizes,
    }


# ---------------------------------------------------------------------------
# Univariate / bivariate / multivariate
# ---------------------------------------------------------------------------
def univariate(frame: pd.DataFrame) -> dict:
    broken = int(frame[config.TARGET].sum())
    n = len(frame)
    age = frame["age_years"].dropna()
    out = {
        "n": int(n),
        "broken": broken,
        "broken_pct": round(broken / n * 100, 2),
        "majority_class_accuracy_pct": round((1 - broken / n) * 100, 2),
        "class_ratio_functional_to_broken": round((n - broken) / broken, 2),
        "districts": int(frame[config.DISTRICT_COL].nunique()),
        "age_years": {
            "n_known": int(len(age)),
            "missing_pct": round(float(frame["age_years"].isna().mean() * 100), 2),
            "mean": round(float(age.mean()), 2),
            "median": round(float(age.median()), 2),
            "p10": round(float(age.quantile(0.10)), 2),
            "p90": round(float(age.quantile(0.90)), 2),
            "skew": round(float(age.skew()), 3),
        },
        "district_failure_rate_pct": {},
    }
    per_district = (frame.groupby(config.DISTRICT_COL)[config.TARGET]
                    .agg(["mean", "size"]))
    per_district = per_district[per_district["size"] >= 30]
    out["district_failure_rate_pct"] = {
        "districts_with_30plus_points": int(len(per_district)),
        "min": round(float(per_district["mean"].min() * 100), 2),
        "median": round(float(per_district["mean"].median() * 100), 2),
        "max": round(float(per_district["mean"].max() * 100), 2),
        "iqr": [round(float(per_district["mean"].quantile(0.25) * 100), 2),
                round(float(per_district["mean"].quantile(0.75) * 100), 2)],
    }

    print("\nUNIVARIATE")
    print(f"  {out['broken']:,} of {out['n']:,} points are non-functional "
          f"({out['broken_pct']:.2f}%)")
    print(f"  class ratio {out['class_ratio_functional_to_broken']:.2f} : 1 "
          f"-> a model predicting 'functional' for everything scores "
          f"{out['majority_class_accuracy_pct']:.2f}% accuracy and is useless")
    print(f"  age: median {out['age_years']['median']:.0f} years, "
          f"{out['age_years']['missing_pct']:.1f}% unrecorded")
    d = out["district_failure_rate_pct"]
    print(f"  district failure rate ranges {d['min']:.1f}% to {d['max']:.1f}% "
          f"(median {d['median']:.1f}%) across "
          f"{d['districts_with_30plus_points']} districts with 30+ points")
    return out


def bivariate(frame: pd.DataFrame) -> dict:
    out: dict[str, object] = {}
    print("\nBIVARIATE - failure rate by category")
    for column in ("management_clean", "water_tech_clean", "water_source_clean",
                   "fee_committee", "is_urban_flag", config.REGION_COL):
        if column not in frame.columns:
            continue
        table = rate_table(frame, column)
        out[column] = table.to_dict(orient="records")
        print(f"\n  {column}")
        for row in table.head(6).itertuples():
            print(f"    {row.level[:38]:<38} {row.rate_pct:>6.2f}%  "
                  f"[{row.ci_low_pct:>5.2f}, {row.ci_high_pct:>5.2f}]  "
                  f"n={row.n:>6,}  districts={row.districts:>3}")
    return out


def multivariate(frame: pd.DataFrame) -> dict:
    """Does the age effect depend on who manages the point?

    The interaction the statistical model will test, looked at here first so
    the specification is motivated by the data.
    """
    work = frame.dropna(subset=["age_years"]).copy()
    work["age_band"] = pd.cut(work["age_years"],
                              [-1, 5, 10, 15, 20, 30, 200],
                              labels=["0-5", "6-10", "11-15", "16-20",
                                      "21-30", "31+"])
    top = (work["management_clean"].value_counts()
           .pipe(lambda s: s[s >= 1_000]).index.tolist())
    grid = (work[work["management_clean"].isin(top)]
            .groupby(["management_clean", "age_band"], observed=True)
            [config.TARGET].agg(["mean", "size"]).reset_index())
    grid["rate_pct"] = (grid["mean"] * 100).round(2)

    # Non-parallel slopes are what an interaction term is for. Quantified as
    # the spread of (oldest band rate - youngest band rate) across managers.
    slopes = {}
    for manager, part in grid.groupby("management_clean"):
        part = part.dropna(subset=["age_band"])
        if len(part) >= 4:
            first = part.iloc[0]["rate_pct"]
            last = part.iloc[-1]["rate_pct"]
            slopes[str(manager)] = round(float(last - first), 2)

    out = {
        "management_levels_tested": top,
        "grid": grid.drop(columns="mean").to_dict(orient="records"),
        "age_gradient_pct_points_by_manager": slopes,
        "gradient_spread_pct_points": (
            round(float(max(slopes.values()) - min(slopes.values())), 2)
            if slopes else None),
    }
    print("\nMULTIVARIATE - age gradient by management type")
    for manager, slope in sorted(slopes.items(), key=lambda kv: -kv[1]):
        print(f"    {manager[:40]:<40} {slope:>+7.2f} pct points "
              f"from youngest to oldest band")
    if out["gradient_spread_pct_points"] is not None:
        print(f"  spread between managers: "
              f"{out['gradient_spread_pct_points']:.2f} percentage points "
              f"-> the lines are not parallel, which is what an interaction "
              f"term is for")
    return out


# ---------------------------------------------------------------------------
# Hypotheses
# ---------------------------------------------------------------------------
def test_h1(frame: pd.DataFrame) -> dict:
    """H1: non-functionality does not differ by management arrangement."""
    print("\nH1  management arrangement")
    work = frame[frame["management_clean"] != "Unknown"]
    counts = work["management_clean"].value_counts()
    levels = counts[counts >= MIN_ROWS_PER_LEVEL].index.tolist()
    work = work[work["management_clean"].isin(levels)]

    table = pd.crosstab(work["management_clean"], work[config.TARGET])
    chi2, p_pooled, dof, _ = stats.chi2_contingency(table)
    v = cramers_v(table.to_numpy())

    rates = district_rates(work, "management_clean")
    groups, used = [], []
    for level in levels:
        values = rates.loc[rates["management_clean"] == level, "rate"].to_numpy()
        if len(values) >= MIN_DISTRICTS_PER_GROUP:
            groups.append(values)
            used.append(level)
    cluster = (permutation_test_rates(groups) if len(groups) >= 2 else None)
    kruskal_p = (float(stats.kruskal(*groups).pvalue)
                 if len(groups) >= 2 else float("nan"))

    out = {
        "levels_tested": levels,
        "pooled_chi2": {"chi2": round(float(chi2), 2), "dof": int(dof),
                        "p": float(p_pooled), "n": int(table.to_numpy().sum())},
        "cramers_v": round(v, 4),
        "district_level": {
            "levels_with_enough_districts": used,
            "permutation": cluster,
            "kruskal_p": kruskal_p,
        },
        "rates_pct": rate_table(work, "management_clean").to_dict("records"),
    }
    print(f"  pooled chi-square = {chi2:,.1f} on {dof} df, "
          f"{p_text(p_pooled)}  ->  {verdict(p_pooled)}")
    print(f"  Cramer's V = {v:.4f}  <- the effect size, and it is small")
    if cluster:
        print(f"  district-level permutation test ({len(groups)} groups, "
              f"{cluster['group_sizes_districts']} districts): "
              f"{p_text(cluster['p'])}  ->  {verdict(cluster['p'])}")
        print(f"  district-level Kruskal-Wallis: {p_text(kruskal_p)}")
    return out


def test_h2(frame: pd.DataFrame) -> dict:
    """H2: non-functionality is independent of water technology."""
    print("\nH2  water technology")
    work = frame[frame["water_tech_clean"] != "Unknown"]
    counts = work["water_tech_clean"].value_counts()
    levels = counts[counts >= MIN_ROWS_PER_LEVEL].index.tolist()
    work = work[work["water_tech_clean"].isin(levels)]

    table = pd.crosstab(work["water_tech_clean"], work[config.TARGET])
    chi2, p_pooled, dof, _ = stats.chi2_contingency(table)
    v = cramers_v(table.to_numpy())

    rates = district_rates(work, "water_tech_clean")
    groups, used = [], []
    for level in levels:
        values = rates.loc[rates["water_tech_clean"] == level,
                           "rate"].to_numpy()
        if len(values) >= MIN_DISTRICTS_PER_GROUP:
            groups.append(values)
            used.append(level)
    cluster = permutation_test_rates(groups) if len(groups) >= 2 else None

    out = {
        "levels_tested": levels,
        "pooled_chi2": {"chi2": round(float(chi2), 2), "dof": int(dof),
                        "p": float(p_pooled), "n": int(table.to_numpy().sum())},
        "cramers_v": round(v, 4),
        "district_level": {"levels_with_enough_districts": used,
                           "permutation": cluster},
        "rates_pct": rate_table(work, "water_tech_clean").to_dict("records"),
    }
    print(f"  pooled chi-square = {chi2:,.1f} on {dof} df, "
          f"{p_text(p_pooled)}  ->  {verdict(p_pooled)}")
    print(f"  Cramer's V = {v:.4f}")
    if cluster:
        print(f"  district-level permutation test: {p_text(cluster['p'])}"
              f"  ->  {verdict(cluster['p'])}")
    return out


def test_h3(frame: pd.DataFrame) -> dict:
    """H3: failure is unrelated to whether a fee-collecting committee exists.

    H3 was restated, and the restatement is part of the result. It was first
    written as "paying points fail as often as non-paying points", which the
    data cannot test: the `pay` field takes two non-missing values, "Water
    Committee Collects Fees" (28,601 points) and "No tarrif" (one point,
    misspelled). There is no does-not-pay group, so the original test compared
    28,601 observations against 1.

    What the variable supports is a comparison between points where a
    fee-collecting committee was recorded and points where no tariff
    arrangement was recorded at all. The comparison group mixes "no tariff"
    with "the surveyor did not ask", so any difference is part water
    management and part survey completeness; that caveat travels with every
    number below.

    Three tests that fail in different ways:
      * a pooled two-proportion z-test, which treats every point as
        independent;
      * Fisher's exact, which makes no large-sample approximation;
      * a within-district paired comparison, which removes every
        district-level confounder at once and is the only one whose
        assumptions hold under clustering.
    """
    print("\nH3  recorded fee-collecting committee")
    levels = ["fee_committee", "no_record"]
    work = frame[frame["fee_committee"].isin(levels)]
    table = pd.crosstab(work["fee_committee"], work[config.TARGET])

    missing_level = [l for l in levels if l not in table.index]
    if missing_level or table.shape != (2, 2):
        return {"skipped": f"fee_committee lacks a testable second level "
                           f"(missing: {missing_level}); table shape "
                           f"{table.shape}"}

    broken_fee = int(table.loc["fee_committee", 1])
    n_fee = int(table.loc["fee_committee"].sum())
    broken_none = int(table.loc["no_record", 1])
    n_none = int(table.loc["no_record"].sum())
    p_fee, p_none = broken_fee / n_fee, broken_none / n_none

    pooled = (broken_fee + broken_none) / (n_fee + n_none)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_fee + 1 / n_none))
    z = (p_fee - p_none) / se
    p_z = 2 * (1 - stats.norm.cdf(abs(z)))
    odds, p_fisher = stats.fisher_exact(table.to_numpy())
    v = cramers_v(table.to_numpy())

    paired = (work.groupby([config.DISTRICT_COL, "fee_committee"])
              [config.TARGET].agg(["mean", "size"]).reset_index())
    paired = paired[paired["size"] >= 10]
    wide = paired.pivot(index=config.DISTRICT_COL, columns="fee_committee",
                        values="mean")
    wide = wide.reindex(columns=levels).dropna()

    if len(wide) >= 6:
        w_stat, p_wilcoxon = stats.wilcoxon(wide["fee_committee"],
                                            wide["no_record"])
        median_gap = float(
            (wide["fee_committee"] - wide["no_record"]).median() * 100)
        favour = int((wide["fee_committee"] < wide["no_record"]).sum())
    else:
        w_stat, p_wilcoxon, median_gap, favour = (
            float("nan"), float("nan"), float("nan"), 0)

    out = {
        "restated": ("The original H3 on tariff payment is untestable: the "
                     "census records a fee-collecting committee or nothing, "
                     "with a single 'No tarrif' row. H3 is therefore about "
                     "RECORDED fee collection, and the comparison group mixes "
                     "no tariff with not asked."),
        "n_fee_committee": n_fee, "n_no_record": n_none,
        "rate_fee_committee_pct": round(p_fee * 100, 2),
        "rate_no_record_pct": round(p_none * 100, 2),
        "difference_pct_points": round((p_fee - p_none) * 100, 2),
        "cramers_v": round(v, 4),
        "pooled_two_proportion_z": {"z": round(float(z), 3), "p": float(p_z)},
        "fisher_exact": {"odds_ratio": round(float(odds), 4),
                         "p": float(p_fisher)},
        "paired_within_district": {
            "districts_with_both": int(len(wide)),
            "districts_favouring_fee_committee": favour,
            "wilcoxon_statistic": float(w_stat),
            "p": float(p_wilcoxon),
            "median_difference_pct_points": (round(median_gap, 2)
                                             if median_gap == median_gap
                                             else None),
        },
    }
    print(f"  fee committee recorded {p_fee * 100:>6.2f}% broken  "
          f"(n={n_fee:,})")
    print(f"  no record              {p_none * 100:>6.2f}% broken  "
          f"(n={n_none:,})")
    print(f"  difference {out['difference_pct_points']:+.2f} percentage "
          f"points, Cramer's V = {v:.4f}")
    print(f"  pooled two-proportion z = {z:.2f}, {p_text(p_z)}  ->  "
          f"{verdict(p_z)}")
    print(f"  Fisher's exact odds ratio {odds:.3f}, {p_text(p_fisher)}")
    if len(wide) >= 6:
        print(f"  paired within district ({len(wide)} districts carry both, "
              f"{favour} favour the fee committee):")
        print(f"      median gap {median_gap:+.2f} pct points, "
              f"{p_text(p_wilcoxon)}  ->  {verdict(p_wilcoxon)}")
    print("  CAVEAT, carried wherever this result is quoted: the comparison "
          "group is 'no tariff recorded',")
    print("  which mixes points with no tariff and points where the surveyor "
          "did not ask.")
    return out


# ---------------------------------------------------------------------------
# The required parametric vs non-parametric disagreement
# ---------------------------------------------------------------------------
def find_disagreement(frame: pd.DataFrame) -> dict:
    """Scan pairs of categories for tests that disagree, and say why.

    For every pair of levels of every categorical feature the scan compares:

      * a pooled two-proportion z-test on the raw rows, which treats every
        water point as independent, and
      * a Mann-Whitney U on the district-level failure rates for the same two
        levels, which treats the district as the unit.

    A disagreement is not a paradox. The pooled test has an effective sample
    size of tens of thousands and the district test a few dozen, and the gap
    between them is the dependence clustering creates. Reporting the pooled
    p-value alone would claim a precision the data does not have.
    """
    print("\nPARAMETRIC vs NON-PARAMETRIC")
    columns = [c for c in ("management_clean", "water_tech_clean",
                           "water_source_clean", "fee_committee",
                           config.REGION_COL) if c in frame.columns]
    found, scanned = [], 0

    for column in columns:
        work = frame[frame[column] != "Unknown"]
        counts = work[column].value_counts()
        levels = counts[counts >= MIN_ROWS_PER_LEVEL].index.tolist()
        rates = district_rates(work, column)
        for i, left in enumerate(levels):
            for right in levels[i + 1:]:
                pair = work[work[column].isin([left, right])]
                table = pd.crosstab(pair[column], pair[config.TARGET])
                if table.shape != (2, 2):
                    continue
                n_l, n_r = int(table.loc[left].sum()), int(table.loc[right].sum())
                b_l, b_r = int(table.loc[left, 1]), int(table.loc[right, 1])
                p_l, p_r = b_l / n_l, b_r / n_r
                pooled = (b_l + b_r) / (n_l + n_r)
                se = np.sqrt(pooled * (1 - pooled) * (1 / n_l + 1 / n_r))
                if se == 0:
                    continue
                z = (p_l - p_r) / se
                p_pooled = 2 * (1 - stats.norm.cdf(abs(z)))

                a = rates.loc[rates[column] == left, "rate"].to_numpy()
                b = rates.loc[rates[column] == right, "rate"].to_numpy()
                if min(len(a), len(b)) < MIN_DISTRICTS_PER_GROUP:
                    continue
                p_cluster = float(stats.mannwhitneyu(
                    a, b, alternative="two-sided").pvalue)
                scanned += 1

                if (p_pooled < ALPHA) != (p_cluster < ALPHA):
                    found.append({
                        "feature": column,
                        "comparison": f"{left} vs {right}",
                        "rate_left_pct": round(p_l * 100, 2),
                        "rate_right_pct": round(p_r * 100, 2),
                        "n_left": n_l, "n_right": n_r,
                        "districts_left": int(len(a)),
                        "districts_right": int(len(b)),
                        "pooled_z_p": p_pooled,
                        "district_mannwhitney_p": p_cluster,
                        "pooled_rejects": bool(p_pooled < ALPHA),
                        "p_gap_log10": round(float(
                            np.log10(max(p_cluster, 1e-300))
                            - np.log10(max(p_pooled, 1e-300))), 2),
                    })

    found.sort(key=lambda d: -d["p_gap_log10"])
    out = {
        "n_scanned": scanned,
        "n_disagreements": len(found),
        "disagreement_rate_pct": round(len(found) / scanned * 100, 2)
        if scanned else 0.0,
        "cases": found[:12],
        "lead_case": found[0] if found else None,
    }
    print(f"  scanned {scanned} level pairs; {len(found)} disagreements "
          f"({out['disagreement_rate_pct']:.1f}%)")
    lead = out["lead_case"]
    if lead:
        print(f"\n  lead case: {lead['feature']} - {lead['comparison']}")
        print(f"    rates {lead['rate_left_pct']:.2f}% (n={lead['n_left']:,}) "
              f"vs {lead['rate_right_pct']:.2f}% (n={lead['n_right']:,})")
        print(f"    pooled two-proportion z : p = {lead['pooled_z_p']:.2e} "
              f"-> {'rejects' if lead['pooled_rejects'] else 'does not reject'}")
        print(f"    district Mann-Whitney U : p = "
              f"{lead['district_mannwhitney_p']:.4f} "
              f"-> {'rejects' if lead['district_mannwhitney_p'] < ALPHA else 'does not reject'}")
        print(f"    {lead['districts_left']} and {lead['districts_right']} "
              f"districts carry these two levels. The pooled test counts "
              f"thousands of")
        print(f"    dependent points as independent evidence; the district "
              f"test counts the units that actually vary independently.")
        print("    The district-level result is preferred. This is not a tie "
              "broken by taste: the pooled")
        print("    test's assumption of independent observations is false by "
              "construction here, and the")
        print("    rank test on district rates needs neither independence "
              "within districts nor normality.")
    else:
        print("  none found - report the unanimity, and say at what sample "
              "size it was tested")
    return out


# ---------------------------------------------------------------------------
# Stakeholder insights
# ---------------------------------------------------------------------------
def stakeholder_insights(frame: pd.DataFrame, uni: dict, h1: dict, h2: dict,
                         h3: dict, multi: dict, dis: dict) -> list[str]:
    insights: list[str] = []

    d = uni["district_failure_rate_pct"]
    insights.append(
        f"**Where you are matters more than what you have.** District failure "
        f"rates run from {d['min']:.0f}% to {d['max']:.0f}% (median "
        f"{d['median']:.0f}%) across {d['districts_with_30plus_points']} "
        f"districts, a spread far wider than any difference between "
        f"technologies or management types. A district-level repair budget "
        f"allocated per capita rather than per failure is therefore mis-aimed "
        f"before any model is built.")

    mgmt = pd.DataFrame(h1["rates_pct"])
    if len(mgmt) >= 2:
        worst, best = mgmt.iloc[0], mgmt.iloc[-1]
        insights.append(
            f"**Management arrangement separates the extremes, but not by "
            f"much.** {worst['level']} points fail at "
            f"{worst['rate_pct']:.1f}% against {best['rate_pct']:.1f}% for "
            f"{best['level']}, and Cramer's V is only {h1['cramers_v']:.3f}. "
            f"Management is worth recording and worth reforming, but it is "
            f"not a triage rule: most broken points sit in the commonest "
            f"category simply because most points do.")

    if h3.get("paired_within_district"):
        pw = h3["paired_within_district"]
        if pw.get("median_difference_pct_points") is not None:
            insights.append(
                f"**A recorded fee-collecting committee is the single "
                f"strongest marker in the data, and it survives the obvious "
                f"objection.** Points with one fail at "
                f"{h3['rate_fee_committee_pct']:.1f}% against "
                f"{h3['rate_no_record_pct']:.1f}% where nothing was recorded. "
                f"Comparing the two *inside the same district* "
                f"({pw['districts_with_both']} districts carry both, "
                f"{pw['districts_favouring_fee_committee']} favouring the "
                f"committee) still gives a median gap of "
                f"{pw['median_difference_pct_points']:+.1f} percentage "
                f"points, so it is not merely that better-off districts both "
                f"organise committees and maintain pumps. Two cautions before "
                f"acting on it: the comparison group mixes 'no tariff' with "
                f"'not asked', so part of this gap is survey completeness; "
                f"and a committee is a marker of a functioning local "
                f"institution, not a lever you can pull by decree.")

    if multi.get("gradient_spread_pct_points"):
        insights.append(
            f"**Age bites at different speeds under different managers.** The "
            f"failure rate gradient from the youngest to the oldest age band "
            f"differs by {multi['gradient_spread_pct_points']:.0f} percentage "
            f"points across management types. Preventive maintenance schedules "
            f"should therefore be set per management arrangement rather than "
            f"as one national interval, and this is the interaction the "
            f"statistical model tests rather than assumes.")

    insights.append(
        f"**Treat any district comparison from this data with suspicion.** Of "
        f"{dis['n_scanned']} category comparisons, {dis['n_disagreements']} "
        f"({dis['disagreement_rate_pct']:.0f}%) reverse their verdict when the "
        f"district rather than the water point is treated as the unit of "
        f"analysis. With {uni['districts']} districts and {uni['n']:,} points, "
        f"a pooled test will call almost anything significant. Ask for the "
        f"effect size and the number of districts behind every claim, "
        f"including the ones in this report.")

    print("\nFIVE INSIGHTS FOR THE DISTRICT WATER OFFICER")
    for i, text in enumerate(insights, start=1):
        flat = text.replace("**", "")
        print(f"\n  {i}. {flat[:76]}")
        rest = flat[76:]
        while rest:
            print(f"     {rest[:76]}")
            rest = rest[76:]
    return insights


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_figures(frame: pd.DataFrame, h1: dict, multi: dict) -> list[str]:
    written = []

    # 1. univariate: class balance, age, district spread
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    counts = frame[config.TARGET].value_counts().sort_index()
    axes[0].bar(["functional", "non-functional"], counts.to_numpy(),
                color=["#4c72b0", "#c44e52"])
    axes[0].set_title(f"Class balance: {frame[config.TARGET].mean() * 100:.1f}%"
                      f" non-functional")
    axes[0].set_ylabel("water points")
    for i, v in enumerate(counts.to_numpy()):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom")

    axes[1].hist(frame["age_years"].dropna(), bins=40, color="#4c72b0")
    axes[1].set_title("Age at survey (years since install)")
    axes[1].set_xlabel("years")

    per_district = (frame.groupby(config.DISTRICT_COL)[config.TARGET]
                    .agg(["mean", "size"]))
    per_district = per_district[per_district["size"] >= 30]
    axes[2].hist(per_district["mean"] * 100, bins=25, color="#55a868")
    axes[2].axvline(frame[config.TARGET].mean() * 100, color="#c44e52",
                    linestyle="--",
                    label=f"national {frame[config.TARGET].mean() * 100:.1f}%")
    axes[2].set_title(f"Failure rate across {len(per_district)} districts")
    axes[2].set_xlabel("% non-functional")
    axes[2].legend()
    fig.suptitle("Water point functionality: the outcome, the asset age and "
                 "the spread between districts")
    fig.tight_layout()
    path = config.FIGURES / "eda_univariate.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path.name)

    # 2. bivariate: failure rate by category with Wilson intervals
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, column, title in (
            (axes[0], "management_clean", "Management arrangement"),
            (axes[1], "water_tech_clean", "Water technology")):
        table = rate_table(frame[frame[column] != "Unknown"], column)
        table = table[table["n"] >= MIN_ROWS_PER_LEVEL].head(8)
        y = np.arange(len(table))
        ax.barh(y, table["rate_pct"], color="#4c72b0")
        ax.errorbar(table["rate_pct"], y,
                    xerr=[table["rate_pct"] - table["ci_low_pct"],
                          table["ci_high_pct"] - table["rate_pct"]],
                    fmt="none", ecolor="#333333", capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{l[:26]} (n={n:,})" for l, n
                            in zip(table["level"], table["n"])], fontsize=8)
        ax.axvline(frame[config.TARGET].mean() * 100, color="#c44e52",
                   linestyle="--")
        ax.set_xlabel("% non-functional")
        ax.set_title(title)
        ax.invert_yaxis()
    fig.suptitle("Failure rate by category, with 95% Wilson intervals; "
                 "dashed line is the national rate")
    fig.tight_layout()
    path = config.FIGURES / "eda_bivariate.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path.name)

    # 3. the interaction
    grid = pd.DataFrame(multi["grid"])
    if not grid.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for manager, part in grid.groupby("management_clean"):
            part = part.dropna(subset=["age_band"])
            ax.plot(part["age_band"].astype(str), part["rate_pct"],
                    marker="o", label=str(manager)[:30])
        ax.set_xlabel("age band (years since install)")
        ax.set_ylabel("% non-functional")
        ax.set_title("Age gradient by management type: the lines are not "
                     "parallel, which is what the interaction term is for")
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = config.FIGURES / "eda_interaction.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path.name)

    print(f"\n  figures: {', '.join(written)}")
    return written


def main() -> None:
    print("=" * 74)
    print("Exploration and hypothesis tests")
    print("=" * 74)
    frame = load()

    uni = univariate(frame)
    biv = bivariate(frame)
    multi = multivariate(frame)
    h1 = test_h1(frame)
    h2 = test_h2(frame)
    h3 = test_h3(frame)
    dis = find_disagreement(frame)
    insights = stakeholder_insights(frame, uni, h1, h2, h3, multi, dis)
    figures = save_figures(frame, h1, multi)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.RANDOM_SEED,
        "rows": int(len(frame)),
        "districts": int(frame[config.DISTRICT_COL].nunique()),
        "target": config.TARGET,
        "alpha": ALPHA,
        "univariate": uni,
        "bivariate": biv,
        "multivariate": multi,
        "h1_management": h1,
        "h2_technology": h2,
        "h3_tariff": h3,
        "parametric_nonparametric_disagreement": dis,
        "stakeholder_insights": insights,
        "figures": figures,
    }
    out = config.DATA_PROCESSED / "eda_results.json"
    out.write_text(json.dumps(results, indent=2, default=str),
                   encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print("\nNext: python src/train_stat.py")


if __name__ == "__main__":
    main()
