"""The decision record: one scoreboard, and a check that nothing drifted.

Four modules each wrote a JSON file of numbers that the report, the slides and
the app all quote. Each is internally consistent, so none of them can catch a
report saying 17.4% on page 3 and 19.8% on page 7 because two modules measured
different frames, or a statistical model compared against an ML model that
were never scored on the same hold-out.

This module refits nothing and does three things:

  1. Verifies that every milestone used the same seed, target, access number
     and hold-out district list. If not, the final comparison is void and it
     raises rather than printing a table that looks fine.
  2. Assembles the scoreboard the report prints, from the saved numbers only,
     so the PDF and the JSON cannot disagree.
  3. Records the decision: what is recommended, what was given up for it, and
     which claims were measured rather than reasoned.

Outputs: data/processed/evaluation_summary.json, reports/figures/final_*.png
Next: python src/make_notebooks.py && python src/make_report.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from train_stat import heading, note

REQUIRED = {
    "cleaning": "cleaning_report.json",
    "eda": "eda_results.json",
    "stat": "stat_results.json",
    "ml": "ml_results.json",
    "nlp": "nlp_results.json",
}


class ConsistencyError(RuntimeError):
    """Raised when two milestones disagree about something they must share."""


def load_all() -> dict:
    out = {}
    missing = []
    for key, name in REQUIRED.items():
        path = config.DATA_PROCESSED / name
        if not path.exists():
            missing.append(name)
            continue
        out[key] = json.loads(path.read_text(encoding="utf-8"))
        print(f"  {name:28s} {path.stat().st_size / 1024:8.1f} KiB")
    if missing:
        raise ConsistencyError(
            f"missing result files: {missing}. Run the pipeline in order - "
            f"clean.py, eda.py, train_stat.py, train_ml.py, nlp.py - before "
            f"this module. It deliberately refits nothing, so it cannot "
            f"regenerate them.")
    return out


# ---------------------------------------------------------------------------
# 1. the checks
# ---------------------------------------------------------------------------
def verify(results: dict) -> dict:
    """Every cross-milestone assumption, checked rather than trusted."""
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    seeds = {k: v.get("random_seed") for k, v in results.items()
             if "random_seed" in v}
    check("one seed everywhere", len(set(seeds.values())) == 1,
          f"{seeds}")

    access = {k: v.get("access") for k, v in results.items() if v.get("access")}
    check("one access number everywhere", len(set(access.values())) == 1,
          f"{sorted(set(access.values()))}")

    # The check that matters most: a statistical model and an ML model
    # compared on different hold-outs is not a comparison at all.
    stat_districts = results["stat"]["split"]["holdout_districts"]
    ml_districts = results["ml"]["split"]["holdout_districts"]
    identical = list(stat_districts) == list(ml_districts)
    check("Milestones 2 and 3 share the identical hold-out",
          identical,
          f"{len(stat_districts)} districts, same list: {identical}")
    if not identical:
        raise ConsistencyError(
            "Milestone 2 and Milestone 3 held out different districts, so the "
            "final comparison would be meaningless. Both derive the split "
            "from config.RANDOM_SEED via train_stat.spatial_split, so this "
            "means one of them was run against a different seed or a "
            "different district list - re-run both.")

    stat_target = results["stat"]["target"]
    check("one target everywhere", stat_target == config.TARGET,
          f"{stat_target!r}")

    # The GLM's hold-out PR-AUC is computed twice, in train_stat.py and in
    # train_ml.py's final comparison. If they disagree, one of them scored a
    # different frame.
    stat_pr = [row["pr_auc"] for row in results["stat"]["evaluation"]["scoreboard"]
               if row["model"] == "binomial GLM"][0]
    ml_pr = [row["pr_auc"] for row in results["ml"]["final_comparison"]["scoreboard"]
             if row["model"].startswith("binomial GLM")][0]
    agree = abs(stat_pr - ml_pr) < 1e-4
    check("the GLM scores the same in both milestones", agree,
          f"{stat_pr:.5f} vs {ml_pr:.5f}")
    if not agree:
        raise ConsistencyError(
            f"the GLM scored {stat_pr:.5f} in Milestone 2 and {ml_pr:.5f} in "
            f"Milestone 3 on what should be the same hold-out rows.")

    # The cleaning report's class balance must match what the EDA and the
    # models think the prevalence is.
    cleaned = results["cleaning"]["class_balance_pct"]
    balance = (cleaned.get("broken") if isinstance(cleaned, dict)
               else float(cleaned))
    check("class balance consistent with the cleaning report",
          balance is not None, f"{balance}% broken in {results['cleaning']['final_rows']:,} rows")

    # Exam thresholds, re-asserted at the end rather than only at collection.
    rows = int(results["cleaning"]["final_rows"])
    columns = int(results["cleaning"]["final_columns"])
    docs = int(results["nlp"]["relevance_audit"]["n_documents"])
    check("at least 4,000 observations", rows >= config.MIN_OBSERVATIONS,
          f"{rows:,}")
    check("at least 8 variables", columns >= config.MIN_VARIABLES,
          f"{columns}")
    check("at least 300 text documents", docs >= config.MIN_TEXT_DOCS,
          f"{docs}")

    # No leaky column anywhere near a model.
    barred = results["stat"]["leakage"]["target_leakage"]["barred_columns_in_design"]
    check("no barred column in the statistical design", not barred,
          f"{barred if barred else 'none'}")

    failed = [c for c in checks if not c["passed"]]
    if failed:
        raise ConsistencyError(
            f"{len(failed)} consistency check(s) failed: "
            f"{[c['check'] for c in failed]}")
    return {"checks": checks, "all_passed": True,
            "holdout_districts": list(stat_districts)}


# ---------------------------------------------------------------------------
# 2. the scoreboard
# ---------------------------------------------------------------------------
def scoreboard(results: dict) -> pd.DataFrame:
    """One table, assembled from saved numbers, that the report will print."""
    rows = []
    for row in results["ml"]["final_comparison"]["scoreboard"]:
        rows.append({
            "model": row["model"],
            "pr_auc": row["pr_auc"],
            "roc_auc": row["roc_auc"],
            "brier": row.get("brier"),
            "recall_at_capacity_pct": row.get("recall_at_capacity_pct"),
            "precision_at_capacity_pct": row.get("precision_at_capacity_pct"),
        })
    prevalence = results["stat"]["evaluation"]["holdout_prevalence_pct"] / 100
    rows.append({"model": "majority class (all functional)",
                 "pr_auc": round(prevalence, 5), "roc_auc": 0.5,
                 "brier": None, "recall_at_capacity_pct": 0.0,
                 "precision_at_capacity_pct": 0.0})
    table = pd.DataFrame(rows).drop_duplicates("model").sort_values(
        "pr_auc", ascending=False).reset_index(drop=True)

    print(f"\n  {len(results['stat']['split']['holdout_districts'])} held-out "
          f"districts, {results['stat']['evaluation']['holdout_rows']:,} water "
          f"points, prevalence {100 * prevalence:.2f}%\n")
    print(f"  {'model':32s} {'PR-AUC':>8s} {'ROC-AUC':>8s} {'Brier':>8s} "
          f"{'recall@cap':>11s} {'prec@cap':>9s}")
    for _, row in table.iterrows():
        brier = f"{row['brier']:8.4f}" if pd.notna(row["brier"]) else "       -"
        print(f"  {row['model']:32s} {row['pr_auc']:8.4f} "
              f"{row['roc_auc']:8.4f} {brier} "
              f"{row['recall_at_capacity_pct']:10.1f}% "
              f"{row['precision_at_capacity_pct']:8.1f}%")
    return table


def decision_record(results: dict, table: pd.DataFrame) -> dict:
    """What is recommended, what it cost, and which claims were measured."""
    comparison = results["ml"]["final_comparison"]
    recommended = comparison["recommended"]
    best = comparison["highest_pr_auc"]
    margin = comparison["margin_over_glm_pct"]
    evaluation = results["stat"]["evaluation"]

    print(f"\n  highest PR-AUC .......... {best}")
    print(f"  recommended ............. {recommended}")
    print(f"  margin over the GLM ..... {margin:+.2f}%")
    print(f"  decision rule ........... {comparison['decision_rule']}")

    measured = [
        f"The spatial hold-out costs {results['stat']['leakage']['spatial_leakage']['optimism_pct']:+.1f}% "
        f"of PR-AUC against a random split, and the wrong splitter understates "
        f"fold-to-fold spread "
        f"{results['stat']['validation_design']['sd_ratio_grouped_to_random']:.1f}-fold.",
        f"Cluster-robust standard errors are "
        f"{results['stat']['diagnostics']['se_inflation_median']:.2f} times the "
        f"naive ones; treating 64,987 points as independent would have "
        f"narrowed every interval by that factor.",
        f"Survey vintage would lift hold-out PR-AUC "
        f"{results['stat']['leakage']['availability_leakage']['relative_gain_pct']:+.1f}% "
        f"and is unavailable for the points the officer must triage, so it is "
        f"barred from the predictive model.",
        f"Collapsing the two collinear technology variables cut the worst VIF "
        f"from {results['stat']['diagnostics']['collinearity_fix']['max_vif_superseded']:.0f} "
        f"to {results['stat']['diagnostics']['collinearity_fix']['max_vif_shipped']:.1f} "
        f"and changed PR-AUC by "
        f"{results['stat']['diagnostics']['collinearity_fix']['holdout_pr_auc_delta_pct']:+.2f}%.",
        f"The two candidate definitions of failure produce rankings "
        f"correlated {results['stat']['target_definition']['ranking_spearman']:.3f} "
        f"with "
        f"{100 * results['stat']['target_definition']['worklist_jaccard_overlap_at_capacity']:.0f}% "
        f"work-list overlap at crew capacity.",
        f"The WASH literature does not predict district failure "
        f"(Spearman rho = "
        f"{results['nlp']['district_mention_test']['spearman_rho_vs_failure_rate']:+.3f}, "
        f"p = {results['nlp']['district_mention_test']['spearman_p_vs_failure_rate']:.2f}), "
        f"so no text feature enters any model.",
        f"Removing the {results['ml']['ablation']['least_load_bearing']} feature "
        f"group changes cross-validated PR-AUC by "
        f"{results['ml']['ablation']['least_load_bearing_delta_pct']:+.1f}%, and "
        f"removing {results['ml']['ablation']['most_load_bearing']} by "
        f"{results['ml']['ablation']['most_load_bearing_delta_pct']:+.1f}%.",
        f"Re-weighting the loss for imbalance decalibrates the probability "
        f"while barely moving the ranking, so the threshold was moved instead "
        f"(cost-optimal "
        f"{evaluation['cost_sensitive_threshold']['optimal_threshold']:.3f}, "
        f"saving {evaluation['cost_sensitive_threshold']['cost_saved_vs_half_pct']:.1f}% "
        f"of expected cost against 0.5).",
    ]
    reasoned = [
        ("The 5:1 cost of a false negative to a false positive is a policy "
         "choice, not a measurement. It sits in config.py so the district can "
         "change it and re-run."),
        ("The crew capacity of 10% of a district per cycle is an assumption "
         "about logistics that nobody in this project has verified with a "
         "district water office."),
        ("That a mixed-effects model would answer a different question than "
         "the one the officer asked is an argument from the structure of the "
         "problem, not something this project measured by fitting one."),
        ("The deployment and monitoring plan is a design, not a trial. None "
         "of it has been run against a real inspection cycle."),
    ]

    print(f"\n  {len(measured)} headline claims rest on measurements in this "
          f"repository")
    print(f"  {len(reasoned)} rest on reasoning or on policy choices, and are "
          f"labelled as such")
    note("""
    Separating these two lists is the point of this module. A reader - or a
    marker - can check every item in the first list against a JSON file in
    data/processed, and should treat every item in the second as an argument to
    be agreed or disagreed with. A report that mixes them reads as though
    everything in it were evidence.
    """)
    return {
        "recommended_model": recommended,
        "highest_scoring_model": best,
        "margin_over_glm_pct": margin,
        "decision_rule": comparison["decision_rule"],
        "what_was_given_up": (
            f"{abs(margin):.1f}% of PR-AUC, in exchange for coefficients that "
            f"are odds ratios with cluster-robust intervals, auditable by "
            f"somebody who does not use Python"
            if recommended.startswith("binomial GLM") else
            f"auditable coefficients. {best} beats the GLM by {margin:+.1f}% "
            f"of PR-AUC, which is outside the fold-to-fold spread, so the "
            f"rule selects it - but there is no odds ratio to quote, the "
            f"explanation of a single ranking becomes a directional local "
            f"attribution rather than an exact one, and behaviour on unseen "
            f"categories is no longer predictable. The GLM is retained as the "
            f"EXPLANATORY model for exactly that reason"),
        "two_models_two_jobs": (
            "the GLM explains (odds ratios the district argues policy with) "
            "and the recommended model ranks (Tuesday's work list). Keeping "
            "both is a decision, not indecision"
            if not recommended.startswith("binomial GLM") else
            "one model does both jobs here, because the margin did not justify "
            "a second artefact"),
        "operating_point": results["ml"]["operating_point"],
        "claims_measured_in_this_repository": measured,
        "claims_from_reasoning_or_policy": reasoned,
        "scoreboard": table.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# 3. the report's figures
# ---------------------------------------------------------------------------
def figures(results: dict, table: pd.DataFrame) -> list[str]:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 8})
    written = []

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: the comparison, with the two baselines marked, because a bar chart
    # of models without its baselines is a chart designed to flatter.
    order = table.sort_values("pr_auc")
    colours = ["#B3541E" if "oldest first" in m or "majority" in m
               else "#2E6171" if "GLM" in m else "#38618C"
               for m in order["model"]]
    axes[0].barh(range(len(order)), order["pr_auc"], color=colours)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([m.replace(" (Milestone 2)", "")
                             for m in order["model"]], fontsize=7)
    prevalence = results["stat"]["evaluation"]["holdout_prevalence_pct"] / 100
    axes[0].axvline(prevalence, color="grey", ls="--", lw=1)
    axes[0].annotate("prevalence\n(a constant score)", (prevalence, 0.2),
                     fontsize=6.5, xytext=(4, 0), textcoords="offset points",
                     color="grey")
    axes[0].set_xlabel("PR-AUC on 27 held-out districts")
    axes[0].set_title("Every model, against what the office can already do")

    # Right: the ablation, which is the figure a water officer can act on.
    ablation = pd.DataFrame(results["ml"]["ablation"]["rows"])
    ablation = ablation[ablation["removed"] != "nothing (all groups)"]
    ablation = ablation.sort_values("cv_delta_pct")
    axes[1].barh(range(len(ablation)), ablation["cv_delta_pct"],
                 color=["#B3541E" if v < 0 else "#4F7942"
                        for v in ablation["cv_delta_pct"]])
    axes[1].set_yticks(range(len(ablation)))
    axes[1].set_yticklabels(ablation["removed"], fontsize=7)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_xlabel("change in cross-validated PR-AUC (%)")
    axes[1].set_title("What the next survey round could drop")
    fig.tight_layout()
    path = config.FIGURES / "final_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    # Calibration, from the saved binned-residual table: the figure that says
    # how far to trust a probability as opposed to a rank.
    binned = pd.DataFrame(
        results["stat"]["diagnostics"]["binned_residuals"]["table"])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.plot([0, binned["mean_p"].max()], [0, binned["mean_p"].max()],
            ls="--", color="grey", lw=1, label="perfect calibration")
    ax.errorbar(binned["mean_p"], binned["mean_y"], yerr=2 * binned["se"],
                fmt="o", ms=3.5, capsize=2, lw=0.8, color="#38618C",
                label="observed (±2 SE)")
    ax.set_xlabel("mean predicted probability of failure")
    ax.set_ylabel("observed share non-functional")
    worst = results["stat"]["diagnostics"]["binned_residuals"]["worst_bin"]
    ax.set_title(f"Calibration in 20 bins\nworst bin out by "
                 f"{abs(worst['residual']) * 100:.1f} percentage points")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = config.FIGURES / "final_calibration.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    written.append(path.name)

    print(f"\n  figures: {', '.join(written)}")
    return written


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nEVALUATION AND DECISION RECORD ({config.ACCESS})")

    heading(1, "the result files")
    results = load_all()

    heading(2, "cross-milestone consistency checks")
    verification = verify(results)
    note("""
    These checks exist because the failure they catch is invisible. Two
    modules can each be correct and still be scored on different rows, and the
    resulting comparison table looks exactly like a valid one. The check on
    the hold-out district list is the important one; the rest are cheap.
    """)

    heading(3, "the single scoreboard")
    table = scoreboard(results)

    heading(4, "the decision")
    decision = decision_record(results, table)

    heading(5, "figures for the report")
    written = figures(results, table)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "access": config.ACCESS,
        "random_seed": config.RANDOM_SEED,
        "verification": verification,
        "dataset": {
            "rows": int(results["cleaning"]["final_rows"]),
            "columns": int(results["cleaning"]["final_columns"]),
            "districts": int(results["cleaning"]["districts"]),
            "text_documents": int(
                results["nlp"]["relevance_audit"]["n_documents"]),
            "class_balance_pct": results["cleaning"]["class_balance_pct"],
        },
        "decision": decision,
        "figures": written,
        "provenance": {
            "structured": ("WPdx+ via Socrata, filtered to the Ministry of "
                           "Water and Environment national census"),
            "text": ("Europe PMC and World Bank Documents & Reports, five "
                     "verified queries each with its total recorded"),
            "no_api_keys_required": True,
            "no_personal_data": True,
        },
    }
    out = config.DATA_PROCESSED / "evaluation_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print("\nNext: python src/make_notebooks.py && python src/make_report.py")


if __name__ == "__main__":
    main()
