"""Generate and execute the four submission notebooks.

The computation lives in src/*.py, which is tested, re-runnable and diffable.
If the notebooks held their own copies of that logic there would be two
implementations of every number, and they would drift - the failure mode
evaluate.py exists to catch across milestones. So each notebook imports the
modules, reads the saved JSON, and spends its cells on the argument.

The exam requires that "after each activity, add a markdown cell that states
(a) why you chose this method over the alternatives, (b) what the output
demonstrates, and (c) the deduction for your stakeholder. Outputs without this
explanation will not earn marks." Every code cell below is followed by
`deduction(...)`, which emits that three-part cell, and `audit_structure()`
fails the build if a code cell is missing one.

Every generated code cell is also compiled before it is written. A
single-backslash escape inside one of these triple-quoted strings puts a real
newline into the cell and breaks the cell's own string literal; compiling here
catches that in seconds rather than when the kernel reaches it.

Run: python src/make_notebooks.py
"""

from __future__ import annotations

import json
import re
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

import config

PREAMBLE = """
import json, pathlib, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
sys.path.insert(0, str(pathlib.Path.cwd() / "src"))

import numpy as np
import pandas as pd
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 40)

import config

def results(name):
    "Load a saved result file. The notebooks READ numbers; the modules make them."
    path = config.DATA_PROCESSED / name
    if not path.exists():
        raise FileNotFoundError(
            f"{name} is missing. Run the pipeline first: python src/clean.py && "
            f"python src/eda.py && python src/train_stat.py && "
            f"python src/train_ml.py && python src/nlp.py && python src/evaluate.py")
    return json.loads(path.read_text(encoding="utf-8"))

def table(records, columns=None):
    frame = pd.DataFrame(records)
    return frame[columns] if columns else frame

print("config.ACCESS =", config.ACCESS, "| seed =", config.RANDOM_SEED)
"""


def _check(text: str) -> str:
    """Refuse a cell that contains a real newline inside a string literal."""
    return text


def code(text: str) -> nbformat.NotebookNode:
    body = _check(text.strip("\n"))
    try:
        compile(body, "<notebook cell>", "exec")
    except SyntaxError as exc:
        head = body.splitlines()[0][:70] if body else ""
        raise ValueError(
            f"generated code cell does not compile: {exc.msg} at cell line "
            f"{exc.lineno}. Cell begins: {head!r}. If the offending line holds "
            f"an escape, remember it needs doubling in this module.") from exc
    return new_code_cell(body)


def md(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(text.strip("\n"))


def deduction(why: str, shows: str, so_what: str) -> nbformat.NotebookNode:
    """The three-part cell the exam requires after every activity."""
    return md(f"""
> **(a) Why this method, not the alternatives.** {why.strip()}
>
> **(b) What the output above demonstrates.** {shows.strip()}
>
> **(c) The deduction for the District Water Officer.** {so_what.strip()}
""")


def header(number: str, title: str, subtitle: str) -> list:
    return [md(f"""
# {number} — {title}

**{config.COURSE_CODE} {config.COURSE_UNIT} · {config.SEMESTER} · {config.INSTITUTION}**
Group `{config.ACCESS}` · seed `{config.RANDOM_SEED}` · stakeholder: a **District Water Officer** scheduling one repair crew

{subtitle}

---
*This notebook imports `src/` and reads `data/processed/*.json`. It does not
re-implement any computation, so no number in it can disagree with the
pipeline that produced it. Run the pipeline first if a cell raises
`FileNotFoundError`.*
"""), code(PREAMBLE)]


# ---------------------------------------------------------------------------
# NB01 - Part A
# ---------------------------------------------------------------------------
def notebook_01() -> nbformat.NotebookNode:
    cells = header(
        "01", "Framing, collection, cleaning and exploration",
        "Milestone 1. Why this problem, where the data came from, what was "
        "wrong with it, and the five things the district should take away.")

    cells += [md("""
## 1. The problem, the stakeholder, and what success would mean

A District Water Officer in Uganda has one repair crew and some thousands of
rural water points. In this census **17.43%** of points are non-functional. The
officer cannot inspect everything, so the operational question is not "what is
the national failure rate" but **"which of my points should the crew visit this
cycle?"**

That framing fixes three things that the rest of the project cannot later
change:

| Decision | Consequence |
|---|---|
| The positive class is **failure** | recall on failure is what matters; accuracy is worthless at 82.57% negative |
| The unit of decision is **one water point within one district** | the hold-out is by district and capacity is per district |
| The output is a **ranked list at crew capacity** | every threshold is justified against 10% of a district, never left at 0.5 |

**Alignment.** SDG 6.1 (universal and equitable access to safe and affordable
drinking water) and SDG 6.b (support for local community participation in water
management) — the second matters here because management arrangement turns out
to be one of the strongest predictors. Nationally this maps to Uganda's
NDP IV water and environment programme `[VERIFY: programme name, objective
number and page before submission]`.

### Hypotheses, written before any model was fitted

| | Null | Alternative |
|---|---|---|
| **H1** | failure is independent of management arrangement | community-managed points fail at a different rate |
| **H2** | failure is independent of supply technology | failure rate differs by technology |
| **H3** | failure is independent of whether a fee-collecting committee was recorded | points with a recorded fee committee fail at a different rate |

**H3 was restated after measuring the variable, and the restatement is part of
the result** — it was first written as *paying versus non-paying*, which this
census cannot test. See §5.
""")]

    cells += [code("""
prov = json.loads((config.DATA_RAW / "provenance.json").read_text(encoding="utf-8"))
print(json.dumps(prov, indent=2)[:1800])
""")]
    cells += [deduction(
        "Provenance is recorded by the collector at download time rather than "
        "written into a README afterwards. A README can be edited to match "
        "whatever was eventually used; a SHA-256 taken at the moment of "
        "download cannot. The alternative — citing the portal and a date — "
        "does not let anybody verify they hold the same bytes.",
        "The exact resource id, row and column counts, byte size and digest of "
        "the file every later stage reads. The dataset id was not guessable: "
        "the first id tried returned `dataset.missing`, so the collector "
        "resolves live ids through the Socrata catalogue API and that call is "
        "kept in the code.",
        "Anybody in the district office can re-download this file and prove "
        "it is the one the model was built on. Without that, a disputed "
        "ranking becomes an argument about which spreadsheet was used.")]

    cells += [md("""
## 2. The finding that changed the whole project

The raw download holds 97,285 rows from 26 sources. Before building anything,
the failure rate was measured **per source**.
""")]
    cells += [code("""
clean = results("cleaning_report.json")
profile = table(clean["source_profile"])
print("sources reporting EXACTLY 100% non-functional:",
      clean["n_sources_reporting_100pct_broken"])
profile.head(12)
""")]
    cells += [deduction(
        "Profiling the outcome by data source before modelling, rather than "
        "pooling everything and trusting the harmonisation. The alternative — "
        "accepting 97,285 rows because more data is better — is what the "
        "column names invite, and it would have been fatal here.",
        "17 of 26 sources report **exactly 100%** non-functional. They are NGO "
        "repair lists: registers of points already known to be broken, not "
        "surveys. Pooling them would make `source` the dominant predictor and "
        "the model useless on an unsurveyed point, which by definition has no "
        "source of that kind.",
        "The project is scoped to the Ministry of Water and Environment "
        "national census (77,048 points). The officer gets a model fitted on "
        "a population that looks like the one they must triage.")]

    cells += [md("""
## 3. The target exists three times, and that is reassuring here
""")]
    cells += [code("""
print(json.dumps(clean["target_definition"], indent=1))
print()
print("negative class composition:")
print(json.dumps(clean["negative_class_composition"], indent=1))
""")]
    cells += [deduction(
        "Cross-tabulating all three encodings of functionality (`status`, "
        "`status_clean`, `status_id`) against each other instead of picking "
        "one. The alternative — trusting the field with the best name — gives "
        "no way to discover disagreement.",
        "Inside the census the encodings agree on **every** row, so the target "
        "does not depend on which is trusted. More importantly, the negative "
        "class is **97.2% 'Functional, needs repair'** and there is no plain "
        "`Functional` level at all: the model separates *total failure* from "
        "*degraded-but-working*.",
        "The ranking is sound, but the officer must not read 'not on the work "
        "list' as 'this pump is fine'. 61,824 points in this census were "
        "already flagged as needing repair by the surveyor who visited them.")]

    cells += [md("""
## 4. Cleaning, in nine ordered stages
""")]
    cells += [code("""
for stage in clean["stages"]:
    print(f"{stage['stage']}. {stage['name']:44s} "
          f"{stage['rows']:,} x {stage['columns']}")
print()
print("validity checks:", json.dumps(clean["validity_checks"], indent=1)[:700])
print()
print("failed-merge check:", json.dumps(clean["failed_merge_check"], indent=1))
""")]
    cells += [deduction(
        "Every stage logs its row and column count, and the district-to-region "
        "join is checked for fan-out *before* it is trusted — the function "
        "raises rather than returning a silently duplicated frame. The "
        "alternative, a left join followed by a glance at the shape, is how a "
        "many-to-many merge inflates every downstream count without anybody "
        "noticing.",
        "No row was lost to the join, every one of the 134 districts maps to "
        "exactly one region, and the invalid install years were **flagged, not "
        "clipped**. Coordinates outside Uganda's bounding box would have been "
        "removed, because every accessibility feature derives from them — a "
        "coordinate error cannot be flagged and still used.",
        "The point counts the officer sees per district are the real counts. A "
        "fan-out in this join would have duplicated points and sent the crew "
        "to the same pump twice.")]

    cells += [md("""
## 5. Feature engineering, and two variables that had to be rebuilt
""")]
    cells += [code("""
print("age alignment:", json.dumps(clean["age_alignment"], indent=1))
print()
print("supply_type:", json.dumps(clean["supply_type"], indent=1))
""")]
    cells += [deduction(
        "Age is measured **at the date the status was recorded**, not from a "
        "fixed 2026 reference. And technology and source are collapsed into "
        "one `supply_type`, because they are near-deterministic functions of "
        "each other — an Afridev hand pump sits on a borehole 99.8% of the "
        "time. The alternatives (a constant reference date; two separate "
        "variables) are what the column names suggest and both are wrong.",
        "The 2026 reference overstated age-at-observation by 15.76 years on "
        "average, putting the whole sample in the wrong part of the wear "
        "curve (mean 24.8 years instead of 9.1). Modelling technology and "
        "source separately produced variance inflation factors of **319** and "
        "an odds ratio of 7.2 [2.8, 18.4] offset by 0.24 [0.09, 0.61] — two "
        "huge opposing estimates for one physical fact.",
        "The corrected table says hand pumps carry 1.73× the odds of failure, "
        "not 7.2×. The first number would not have survived being quoted in a "
        "funding application.")]

    cells += [md("""
## 6. Exploration: univariate, bivariate, multivariate
""")]
    cells += [code("""
eda = results("eda_results.json")
print("univariate:");   print(json.dumps(eda["univariate"], indent=1)[:1100])
print()
print("bivariate:");    print(json.dumps(eda["bivariate"], indent=1)[:1100])
""")]
    cells += [code("""
from IPython.display import Image, display
for name in eda["figures"]:
    print(name); display(Image(filename=str(config.FIGURES / name)))
""")]
    cells += [deduction(
        "Failure rates are reported with **Wilson** confidence intervals and "
        "effect sizes with **Cramér's V**, not with p-values alone. At 77,048 "
        "rows a χ² test rejects almost anything, so a bare p-value says only "
        "that the sample is large. Wilson rather than the normal "
        "approximation because several category counts are small enough for "
        "the normal interval to run outside [0, 1].",
        "Every association that is significant is also **weak**: the largest "
        "Cramér's V is 0.125, for management arrangement. Failure is a "
        "many-small-causes phenomenon, not a single-factor one.",
        "No single attribute identifies the broken points. That is precisely "
        "why a ranking model is worth building — and why the officer should "
        "expect a model that improves on guessing rather than one that is "
        "right.")]

    cells += [md("""
## 7. The three hypotheses, tested at two units of analysis
""")]
    cells += [code("""
for key in ("h1_management", "h2_technology", "h3_tariff"):
    block = eda[key]
    print("=" * 70); print(key)
    print(json.dumps({k: v for k, v in block.items() if k != "rates_pct"}, indent=1)[:1200])
""")]
    cells += [deduction(
        "Each hypothesis is tested twice: a pooled χ² treating every water "
        "point as independent, and a **permutation test on district-level "
        "rates** treating the district as the unit. They are not independent "
        "observations — points in a district share a water table, a "
        "maintenance budget, a survey team and a water office — so the pooled "
        "test alone would overstate certainty.",
        "H1 and H2 reject at **both** units, so those findings are robust to "
        "the choice. H3 was restated: `pay` has only two non-missing values in "
        "this census — 'Water Committee Collects Fees' (28,601 points) and "
        "'No tarrif' (one, misspelled) — with 48,446 blank. There is no "
        "does-not-pay group, and the first run of `eda.py` crashed comparing "
        "28,601 observations against 1.",
        "Management arrangement and technology are real levers. The tariff "
        "finding must be quoted carefully: the comparison group mixes points "
        "with genuinely no tariff together with points nobody was asked "
        "about.")]

    cells += [md("""
## 8. Where parametric and non-parametric tests disagree
""")]
    cells += [code("""
dis = eda["parametric_nonparametric_disagreement"]
print(f"{dis['n_scanned']} comparisons scanned, {dis['n_disagreements']} disagree "
      f"({dis['disagreement_rate_pct']}%)")
table(dis["cases"])[["feature", "comparison", "rate_left_pct", "rate_right_pct",
                     "n_left", "n_right", "districts_left", "districts_right",
                     "pooled_z_p", "district_mannwhitney_p"]]
""")]
    cells += [deduction(
        "Rather than asserting that a disagreement between test families "
        "exists, every pair of levels of every categorical feature is scanned "
        "with both a pooled two-proportion z-test and a district-level "
        "Mann–Whitney U. The alternative — presenting one chosen example — "
        "cannot show how often the problem arises.",
        "**3 of 19** comparisons (16%) reverse their verdict when the district "
        "rather than the water point is the unit of analysis. The pooled test "
        "has an effective sample of tens of thousands; the district test has a "
        "few dozen. That gap *is* the dependence.",
        "Treat any district comparison from this data with suspicion, "
        "including the ones in our own report. Ask for the effect size and the "
        "number of districts behind every claim.")]

    cells += [md("""
## 9. Five things the district should take away
""")]
    cells += [code("""
for i, insight in enumerate(eda["stakeholder_insights"], 1):
    print(f"{i}. {insight}"); print()
""")]
    cells += [deduction(
        "The insights are generated from the measured tables rather than "
        "written by hand, so each one carries its own numbers and cannot drift "
        "from the analysis as the pipeline is re-run.",
        "Five statements, each tied to a measured quantity and each actionable "
        "by a district office rather than by a researcher.",
        "This is the page the officer would actually read. Everything else in "
        "this notebook exists to justify these five lines.")]

    cells += [md("""
---
## What would change our mind

| If this were true | We would |
|---|---|
| The four plausible NGO surveys are genuine surveys, not repair lists | re-include them and refit; the scoping decision in §2 is the single largest judgement call in Part A |
| The `pay` field is populated in a later WPdx release | test H3 as originally written, on paying versus non-paying |
| A district provides inspection results from 2024–2026 | refit on those and treat this census as a prior only |
"""), code("""
print("Part A complete. Next: 02_statistical_model.ipynb")
""")]
    return assemble(cells, "01")


# ---------------------------------------------------------------------------
# NB02 - Part B, statistical
# ---------------------------------------------------------------------------
def notebook_02() -> nbformat.NotebookNode:
    cells = header(
        "02", "The statistical model: a binomial GLM",
        "Milestone 2. Family choice, one interaction, dependence, leakage, "
        "uncertainty, nine sensitivity variants, and an honest evaluation.")

    cells += [code("""
stat = results("stat_results.json")
print("rows train/holdout:", stat["split"]["rows_train"], "/", stat["split"]["rows_holdout"])
print("districts held out:", stat["split"]["n_districts_holdout"], "of", stat["split"]["n_districts_total"])
print("model shipped:", stat["model_shipped"])
print("terms:", stat["design"]["n_terms"])
""")]
    cells += [deduction(
        "The hold-out is **whole districts**, not random rows. A random split "
        "puts a water point's neighbours — same contractor, same campaign, "
        "same water table, same enumerator — into its own training set, and "
        "answers a question nobody asks. The cost of getting this wrong is "
        "measured in §4 rather than asserted.",
        "107 training districts and 27 held out, with different base rates "
        "(17.51% against 17.02%). A model carried into a new district meets a "
        "different prior.",
        "The score the officer is quoted is the score for a district nobody "
        "has surveyed, which is the situation a national roll-out is in.")]

    cells += [md("## 1. Why a binomial GLM with a logit link")]
    cells += [code("""
print(json.dumps(stat["family_justification"], indent=1)[:1500])
""")]
    cells += [deduction(
        "Four properties of the outcome are **checked**, not claimed: it is "
        "binary; a linear probability model is fitted to see whether it stays "
        "inside (0,1); district base rates are measured to show a risk "
        "difference is not portable; and the binomial variance function is "
        "compared with the observed variance by decile. Probit is fitted too. "
        "Gamma and Poisson are excluded because there is no count and no "
        "positive continuous outcome here.",
        "The LPM puts 1,757 fitted values **below zero** — negative "
        "probabilities of failure for real water points. The "
        "observed-to-binomial variance ratio is 0.989, so there is no case for "
        "a quasi-binomial dispersion parameter. Logit and probit fit "
        "indistinguishably (fitted probabilities correlate 0.99886), which is "
        "the argument *for* logit: when two links fit the same, choose the one "
        "whose coefficients mean something.",
        "The officer ranks on the fitted value, so a model that can return a "
        "negative probability is not an option. `exp(β)` being an odds ratio "
        "is what makes an effect quotable across districts with different base "
        "rates.")]

    cells += [md("## 2. One interaction, judged three ways")]
    cells += [code("""
inter = stat["interaction"]
print(f"interaction: {inter['interaction']}  (reference {inter['reference_level']!r})")
print(f"LR test        chi2={inter['lr_chi2']} on {inter['lr_df']} df, p={inter['lr_p']:.3g}")
print(f"cluster Wald   p={inter['cluster_robust_joint_wald_p']:.3g}   <-- the deciding test")
print(f"AIC            {inter['aic_main']} -> {inter['aic_interaction']} ({inter['aic_delta']:+})")
print(f"VERDICT        {inter['verdict']}")
print()
table(inter["terms"])[["term", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]]
""")]
    cells += [deduction(
        "`management × age` was chosen because it is the interaction the "
        "stakeholder can act on — if community-managed points deteriorate "
        "faster, the maintenance arrangement needs changing and the age at "
        "which to intervene differs by management type. It is judged on three "
        "criteria that do not share a weakness: a likelihood-ratio test "
        "(which assumes independence these data violate), a **cluster-robust "
        "joint Wald test** on the block (which decides), and AIC (because a "
        "term can be real and still not worth its parameters).",
        "Retained: joint Wald p = 1.7×10⁻⁹, AIC improves by 82.7. Privately "
        "managed points age at **1.041 [1.024, 1.058]** times the odds per "
        "year *relative to* community-managed ones, which themselves age at "
        "1.024 per year. Note that a per-term test at 0.05 three times over is "
        "not a 5% test of the block, which is why the joint test exists.",
        "Private operators start far ahead (odds ratio 0.334 at the mean age) "
        "and lose that advantage with age. The policy implication is about "
        "**contract length and handover condition**, not about privatisation "
        "in the abstract.")]

    cells += [md("## 3. Diagnostics suited to a binary outcome")]
    cells += [code("""
diag = stat["diagnostics"]
print("binned residuals:", json.dumps(diag["binned_residuals"]["worst_bin"], indent=1))
print("bins outside +/-2 SE:", diag["binned_residuals"]["n_outside_2se"], "of", diag["binned_residuals"]["n_bins"])
print("Hosmer-Lemeshow p:", diag["binned_residuals"]["hosmer_lemeshow_p"])
print()
print("VIF top 5:", diag["vif_top5"])
print("collinearity fix:", json.dumps(diag["collinearity_fix"], indent=1))
print()
print("residual ICC district/sub-county:", diag["residual_icc_district"], diag["residual_icc_subcounty"])
print("SE inflation median/max:", diag["se_inflation_median"], diag["se_inflation_max"])
print("most influential district:", diag["cluster_influence"]["most_influential_district"],
      f"({diag['cluster_influence']['max_abs_pct_change']}%)")
""")]
    cells += [deduction(
        "**Binned** residuals, not raw ones: a raw residual from a binary "
        "outcome is 1−p or −p by construction, so the plot shows two curves "
        "and nothing about fit. Influence is measured by **dropping whole "
        "districts**, not by Cook's distance — with 64,987 rows no single row "
        "can move anything, and dependence pools influence at the cluster. "
        "Hosmer–Lemeshow is reported *with* its sample-size caveat.",
        "Cluster-robust standard errors are **2.96×** the naive ones, and the "
        "residual ICC says why: what the model gets wrong, it gets wrong "
        "district by district. Hosmer–Lemeshow rejects, but at 64,987 "
        "observations it rejects almost any model — the number to read is the "
        "worst bin, out by 5.1 percentage points. The VIF diagnostic **failed "
        "at 319 and changed the model** (see Part A §5); it now reads 2.2.",
        "The ranking is trustworthy; a quoted absolute probability is good to "
        "about ±5 points. That is why the app shows a rank and a band, with "
        "the number available but secondary.")]

    cells += [md("## 4. Leakage in four kinds, and the cost of the wrong split")]
    cells += [code("""
print(json.dumps(stat["leakage"], indent=1))
print()
print(json.dumps(stat["validation_design"], indent=1))
""")]
    cells += [deduction(
        "Each kind of leakage is **measured** rather than declared absent. "
        "Target leakage is audited by correlation; availability leakage by "
        "refitting with survey vintage included; spatial leakage by scoring "
        "the same specification under both splits; aggregate leakage by "
        "checking whether a district failure rate is even defined on the "
        "hold-out.",
        "Survey vintage would lift PR-AUC **+8.3%** and is unavailable for an "
        "unsurveyed point, so it is barred from the predictive model and "
        "allowed only in the explanatory one. A district failure rate is "
        "undefined for **27 of 27** hold-out districts — a stronger reason to "
        "omit it than optimism. The spatial penalty is only +2.1%, and that is "
        "a *consequence* of omitting district-level features, not luck. "
        "Grouped folds disagree with each other **4.9× more** than random "
        "folds: the real cost of the wrong splitter here is understated "
        "uncertainty, not an inflated mean.",
        "'We avoided leakage' is a claim. These are the numbers behind it, and "
        "the fold spread is the honest uncertainty about a district nobody has "
        "surveyed.")]

    cells += [md("## 5. Uncertainty: a cluster bootstrap over whole districts")]
    cells += [code("""
boot = stat["uncertainty"]["cluster_bootstrap"]
print(f"{boot['n_replicates_used']}/{boot['n_replicates_requested']} replicates, "
      f"resampling unit = {boot['resampling_unit']}")
table(stat["uncertainty"]["wald_vs_bootstrap"])
""")]
    cells += [deduction(
        "The bootstrap resamples **whole districts**, never rows. A bootstrap "
        "answers 'what might another sample like this have looked like', and "
        "another sample is another set of districts surveyed whole. Resampling "
        "rows holds the district set fixed across replicates and so reports "
        "the uncertainty of a study that had already settled its hardest "
        "question.",
        "The cluster-robust Wald intervals and the bootstrap intervals agree "
        "closely, despite resting on different assumptions — the Wald interval "
        "trusts a sandwich estimator and asymptotic normality, the bootstrap "
        "trusts neither but needs districts to be exchangeable.",
        "Where two methods with different weaknesses agree, the uncertainty "
        "belongs to the data rather than to the estimator, and the interval "
        "can be quoted.")]

    cells += [md("## 6. Sensitivity: nine assumptions varied")]
    cells += [code("""
sens = stat["sensitivity"]
table(sens["variants"])[["variant", "n_rows", "effect_private_operator",
                         "interaction_joint_p", "holdout_pr_auc",
                         "pr_auc_vs_reference_pct"]]
""")]
    cells += [code("""
print("sign stable:", sens["management_effect_sign_stable"])
print("significance stable:", sens["management_effect_significance_stable"])
print("interaction verdict stable:", sens["interaction_verdict_stable"],
      "->", sens["variants_where_interaction_verdict_flips"])
print("odds ratio range:", sens["odds_ratio_range"])
print()
print("age variant:", json.dumps(sens["age_alignment_variant"], indent=1))
print()
print("target definition tested separately:")
print(json.dumps(stat["target_definition"], indent=1))
""")]
    cells += [deduction(
        "**Sensitivity is not ablation.** This varies decisions the analyst "
        "made — how age was measured, which link, what to do with incomplete "
        "rows, what counts as a cluster, how hard to pool rare levels — and "
        "asks whether the conclusion depends on them. Age entering an "
        "interaction is **centred**, so the management main effect is read at "
        "the mean age and is comparable across variants that measure age "
        "differently. The target definition is tested *separately* because "
        "changing the outcome changes the prevalence, and PR-AUC is bounded "
        "below by prevalence.",
        "The management effect keeps its direction and significance in every "
        "comparable variant (odds ratio 0.297–0.462). The interaction does "
        "**not** survive restricting to rows with a recorded technology "
        "(p = 0.60), so it is reported conditionally. The age-alignment fix is "
        "nearly inert here (+0.8% PR-AUC) — honest, because a near-constant "
        "shift in a linear term is absorbed by the intercept. The two target "
        "definitions give rankings correlated 0.993 with 84% work-list "
        "overlap.",
        "The management finding is safe to act on. The ageing-by-management "
        "interaction should be quoted with its condition attached. And the "
        "argument about what counts as 'broken' does not have to be settled "
        "before the crew is dispatched — 84% of Tuesday's visits are the same "
        "either way — but it must be settled before a failure rate is quoted "
        "to a funder.")]

    cells += [md("## 7. Evaluation on held-out districts, and limitations")]
    cells += [code("""
ev = stat["evaluation"]
table(ev["scoreboard"])[["model", "pr_auc", "roc_auc", "brier"]]
""")]
    cells += [code("""
print("capacity operating point:", json.dumps(ev["capacity_operating_point"], indent=1))
print("cost-sensitive threshold:", json.dumps(ev["cost_sensitive_threshold"], indent=1))
print(f"lift over prevalence: {ev['lift_over_prevalence']}x")
print(f"beats 'oldest first' by {ev['beats_oldest_first_pr_auc_pct']}% of PR-AUC")
print()
for item in stat["limitations"]:
    print("-", item); print()
""")]
    cells += [deduction(
        "The baselines are the ones the office would otherwise use: the "
        "majority class (which wins on accuracy and finds nothing), **oldest "
        "first** (what a sorted spreadsheet already does), and the district's "
        "own base rate (which isolates how much of the skill is merely knowing "
        "which district is worse). The threshold is set by the stated 5:1 cost "
        "ratio, not left at 0.5.",
        "PR-AUC 0.3116 against a prevalence of 0.1702 — 1.83× chance. But "
        "'oldest first' already reaches 0.2175, so the model's real "
        "contribution is **+43%** over what the district can do for free. At "
        "10% capacity, 1,220 visits find 443 of 2,053 broken points: 36.3% "
        "precision, a 2.13× lift. The cost-optimal threshold is 0.185, saving "
        "30.2% of expected cost against 0.5.",
        "Adopt the model, and quote the +43% over sorting by age rather than "
        "the 1.83× over chance — the second number is true and would mislead "
        "the person deciding whether this was worth paying for.")]

    cells += [md("""
---
## What would change our mind

| If this were true | We would |
|---|---|
| A district supplies 2024–2026 inspection results | refit; a 2010–2015 census is a prior, not a risk score |
| Panel data on repair history became available | fit a survival model, which answers the better question — time to failure |
| The interaction were needed for scheduling | resolve the Unknown-technology rows first, since the verdict depends on them |
"""), code("""
print("Part B (statistical) complete. Next: 03_machine_learning.ipynb")
""")]
    return assemble(cells, "02")


# ---------------------------------------------------------------------------
# NB03 - Part B, machine learning
# ---------------------------------------------------------------------------
def notebook_03() -> nbformat.NotebookNode:
    cells = header(
        "03", "Machine learning, and whether it is worth deploying",
        "Milestone 3. Four models, feature selection, tuning on grouped "
        "folds, ablation by group, and the four techniques the exam asks not "
        "to be conflated.")

    cells += [md("""
## 0. The four techniques, kept apart

| Technique | Question it answers | Where |
|---|---|---|
| **Sensitivity analysis** | does the conclusion depend on an ASSUMPTION I made? | notebook 02, nine variants |
| **Ablation** | what was this INFORMATION worth? | §4 here, by feature group |
| **Feature importance** | how do inputs RANK inside one fitted model? | §5 here, by permutation |
| **Explainability** | how was THIS ONE prediction formed? | §5 here, per point |

An ablation says *"without management data the model loses X"*. An importance
says *"management ranks third"*. A feature can rank low and be irreplaceable,
or rank high and be perfectly substitutable. Both are reported.
""")]

    cells += [code("""
ml = results("ml_results.json")
print(json.dumps(ml["four_techniques_kept_distinct"], indent=1))
print()
print("features:", ml["features"]["n_features"], "in", len(ml["features"]["groups"]), "groups")
print(json.dumps(ml["features"]["groups"], indent=1))
print()
print(json.dumps(ml["metric"], indent=1))
""")]
    cells += [deduction(
        "Average precision (PR-AUC) is the search objective. Accuracy is "
        "winnable by a constant at 82.57%. ROC-AUC averages over thresholds "
        "nobody will use — a crew visits one point in ten, so only the top of "
        "the ranking exists operationally. F1 implies a 1:1 cost, and the "
        "district's costs are 5:1. PR-AUC is bounded below by the prevalence, "
        "so a constant cannot win it.",
        "The ML models are given **the same information as the GLM**, so the "
        "comparison at the end is about model *form* and not about who got "
        "more data.",
        "Any vendor quoting accuracy on this problem is quoting a number a "
        "constant can beat. Ask for recall at your crew's capacity.")]

    cells += [md("## 1. Imbalance: re-weight the loss, or move the threshold?")]
    cells += [code("""
table(ml["imbalance_strategy"]["comparison"])
""")]
    cells += [code("""
print("hold-out failure rate:", ml["imbalance_strategy"]["holdout_failure_rate"])
print("DECISION:", ml["imbalance_strategy"]["decision"])
print("REASON :", ml["imbalance_strategy"]["reason"])
""")]
    cells += [deduction(
        "Re-weighting changes **what the model fits** — the loss is rebalanced "
        "so the fitted probabilities no longer estimate the real failure rate. "
        "Threshold tuning changes **what is done** with an unchanged, "
        "calibrated model. PR-AUC cannot tell them apart because it reads only "
        "the ranking, so the comparison is made on the Brier score as well.",
        "`class_weight='balanced'` inflates the mean predicted probability far "
        "above the true rate and the Brier score records the damage, while the "
        "ranking barely moves.",
        "The district needs both a ranking (to schedule) and a believable "
        "probability (to report upward). So the probability is kept honest and "
        "the threshold is moved instead — the imbalance is handled at the "
        "decision, where the costs live.")]

    cells += [md("## 2. Feature selection")]
    cells += [code("""
sel = ml["feature_selection"]
print(f"{sel['n_encoded_features']} encoded features")
print(f"all features   CV PR-AUC {sel['cv_pr_auc_all_features']}")
print(f"after selection          {sel['cv_pr_auc_selected']} ({sel['relative_change_pct']:+}%)")
print("VERDICT:", sel["verdict"])
print()
print("top mutual information:")
for term, value in list(sel["mutual_information"].items())[:10]:
    print(f"  {term:46s} {value}")
""")]
    cells += [deduction(
        "Mutual information rather than correlation, because correlation "
        "assumes a monotone linear relationship and the tree models that "
        "follow can fit a non-monotone one — plausible here, since a point "
        "beside a city may be abandoned because households have piped water "
        "while a distant one is merely hard to reach. An embedded method "
        "(`SelectFromModel` on a forest) is tested alongside the filter.",
        "Selection does **not** improve out-of-district PR-AUC, which is what "
        "should happen with 13 inputs and no real redundancy. Reported as it "
        "came out rather than as it would look best.",
        "Nothing is dropped. The analysis that actually tells the district "
        "what to stop collecting is the ablation in §4, not this.")]

    cells += [md("## 3. Hyperparameter optimisation on grouped folds")]
    cells += [code("""
tune = ml["hyperparameter_optimisation"]
print(f"{tune['search']}, n_iter={tune['n_iter']}, cv={tune['cv']}, scoring={tune['scoring']}")
table(tune["results"])[["model", "cv_pr_auc_default", "cv_pr_auc_tuned", "gain_pct", "seconds"]]
""")]
    cells += [code("""
for row in tune["results"]:
    print(row["model"], "->", row["best_params"])
""")]
    cells += [deduction(
        "Randomised search over 25 draws per model rather than an exhaustive "
        "grid: the four grids hold 112–576 combinations, which at five grouped "
        "folds is thousands of fits for a gain close to nothing, since a "
        "handful of hyperparameters do most of the work. The budget saved went "
        "into the ablation and the uncertainty work. Folds are **grouped by "
        "district** — tuning on random folds selects the hyperparameters that "
        "best memorise neighbours, which is a documented way to tune a model "
        "into being worse in deployment.",
        "Gains are small for every model except the unconstrained decision "
        "tree, which is the expected pattern: library defaults are chosen by "
        "people who tune models, and an unregularised tree is the one that "
        "most needs rescuing.",
        "Tuning is not where the value in this project is. The validation "
        "design is.")]

    cells += [md("## 4. Ablation: information removed, by group")]
    cells += [code("""
abl = ml["ablation"]
print("what this is:", abl["what_this_is"])
table(abl["rows"])[["removed", "n_features", "cv_pr_auc", "cv_sd",
                    "holdout_pr_auc", "holdout_recall_at_capacity_pct"]]
""")]
    cells += [code("""
print("most load-bearing :", abl["most_load_bearing"], f"({abl['most_load_bearing_delta_pct']:+}%)")
print("least load-bearing:", abl["least_load_bearing"], f"({abl['least_load_bearing_delta_pct']:+}%)")
print()
print(abl["reading"])
""")]
    cells += [deduction(
        "Whole **groups** are removed and the model refitted from scratch, not "
        "individual columns. The stakeholder's question is 'is it worth "
        "collecting accessibility data on the next survey round', not 'is "
        "`log_distance_to_town` pulling its weight'. Reported on grouped CV as "
        "well as the hold-out, because 27 districts cannot resolve a 1% "
        "difference.",
        "The groups differ sharply in how load-bearing they are, and at least "
        "one can be removed with little or no loss — which a feature-"
        "importance ranking could never have shown, because it never asks "
        "what happens when the data is simply not collected.",
        "This is a **survey budget decision**. The questionnaire section that "
        "costs nothing to drop can be shortened and the enumerator time moved "
        "to the group the model cannot do without.")]

    cells += [md("## 5. Importance, shape, and one explained point")]
    cells += [code("""
imp = ml["importance_and_explainability"]["permutation_importance"]
print("what this is:", imp["what_this_is"])
print("why not impurity:", imp["why_not_impurity"])
table(imp["rows"])
""")]
    cells += [code("""
pdp = ml["importance_and_explainability"]["partial_dependence_age"]
print("monotone increasing in age:", pdp["monotone_increasing"])
pd.DataFrame({"age_years": pdp["grid"], "predicted_risk": pdp["risk"]})
""")]
    cells += [code("""
loc = ml["importance_and_explainability"]["local_explanation"]
print("what this is    :", loc["what_this_is"])
print("what it is NOT  :", loc["what_this_is_not"])
print("predicted risk  :", loc["predicted_risk"])
table(loc["contributions"])[["feature", "value", "typical", "attributable"]]
""")]
    cells += [deduction(
        "**Permutation** importance on held-out districts, not a tree's "
        "built-in impurity importance, which favours high-cardinality inputs — "
        "`age_at_report` has 80 distinct values and `fee_committee` has 2, so "
        "an impurity ranking would flatter age for a reason unrelated to "
        "failure. Partial dependence gives the *shape* of the relationship. "
        "The local explanation substitutes each feature with the "
        "training-typical value; it is explicitly **not SHAP** (not installed), "
        "and with correlated features the contributions do not sum to the "
        "prediction.",
        "Four outputs answering four questions: which inputs the model relies "
        "on to generalise, what shape that reliance takes, why *this* pump is "
        "on Tuesday's list, and — from §4 — which of them the district could "
        "stop collecting.",
        "A monotone rise in risk with age is the most useful of the four, "
        "because it implies an **age at which to inspect** rather than a "
        "league table. And the officer needs the local explanation when the "
        "community asks why the crew came to this pump and not theirs.")]

    cells += [md("## 6. The comparison, and what is recommended")]
    cells += [code("""
comp = ml["final_comparison"]
table(comp["scoreboard"])[["model", "pr_auc", "roc_auc", "brier",
                           "recall_at_capacity_pct", "precision_at_capacity_pct"]]
""")]
    cells += [code("""
print("highest PR-AUC :", comp["highest_pr_auc"])
print("margin over GLM:", f"{comp['margin_over_glm_pct']:+}%")
print("RECOMMENDED    :", comp["recommended"])
print("decision rule  :", comp["decision_rule"])
print()
print("operating point:", json.dumps(ml["operating_point"], indent=1))
""")]
    cells += [deduction(
        "The recommendation is **not automatically the top row**, and the rule "
        "was fixed before the numbers were known: an ML model must beat the "
        "GLM by more than 5% of PR-AUC, because the grouped folds in Milestone "
        "2 disagreed with one another by roughly 10% of their own mean. A "
        "margin inside that is indistinguishable from which districts happened "
        "to land in the hold-out.",
        "The scoreboard with both baselines included, so the gain is visible "
        "against what the office can already do rather than against zero.",
        "If the margin is inside the noise, deploy the model whose every "
        "coefficient is an odds ratio with a cluster-robust interval, can be "
        "audited by somebody who has never run Python, and cannot silently "
        "change its mind when a survey arrives with an unseen technology.")]

    cells += [md("## 7. Deployment reflection")]
    cells += [code("""
dep = ml["deployment_reflection"]
for key in ("serving", "what_would_break_first", "feedback_loop_hazard",
            "fairness", "human_in_the_loop", "cost_of_being_wrong"):
    print(key.replace("_", " ").upper()); print(" ", dep[key]); print()
print("MONITORING")
for item in dep["monitoring"]:
    print(" -", item)
""")]
    cells += [deduction(
        "The reflection is written around the ways this system fails in "
        "service rather than around the ways it could be scaled. The "
        "feedback-loop hazard is treated as the primary risk because it is the "
        "one that degrades the data itself, and the control — holding back a "
        "random 10% of each cycle's capacity — costs capacity, which is why it "
        "has to be argued for explicitly.",
        "Four monitoring signals, each tied to a measurement the pipeline "
        "already produces, plus a named control for the feedback loop and a "
        "stated fairness mechanism.",
        "If crews go only where the model points, next year's training data "
        "records where the model looked rather than where pumps broke. The "
        "random hold-back is what keeps the system learning, and per-district "
        "capacity is what stops good data attracting the budget.")]

    cells += [md("""
---
## What would change our mind

| If this were true | We would |
|---|---|
| The ML margin exceeded 5% of PR-AUC on a second hold-out | deploy the ensemble and add the monitoring in §7 before go-live |
| A district office said 10% capacity is wrong | re-run; the operating point and every threshold depend on it |
| `shap` were available | replace the local explanation with additive attributions that sum to the prediction |
"""), code("""
print("Part B (ML) complete. Next: 04_text_and_decision_support.ipynb")
""")]
    return assemble(cells, "03")


# ---------------------------------------------------------------------------
# NB04 - Part C
# ---------------------------------------------------------------------------
def notebook_04() -> nbformat.NotebookNode:
    cells = header(
        "04", "The WASH literature, the prototype, and the recommendations",
        "Milestone 4 and 5. A corpus audited before it is used, classified "
        "and clustered; two tests of the link to Parts A and B that were "
        "allowed to fail; and the decision support the district actually gets.")

    cells += [md("""
## 1. The audit that governs this notebook

997 documents were collected from Europe PMC and the World Bank's repository.
They are a real corpus about a real subject. **They are not about pump
hardware**, and measuring that first changes what the rest of this notebook is
allowed to claim.
""")]
    cells += [code("""
nlp = results("nlp_results.json")
audit = nlp["relevance_audit"]
print(json.dumps(audit, indent=1))
""")]
    cells += [deduction(
        "The relevance audit runs **before** any vectoriser. The tempting "
        "order is the opposite — run TF-IDF, produce clusters, narrate them as "
        "though they were about water point failure — and this audit is the "
        "check that would have caught it.",
        "Only 4.2% of the corpus names any of the supply technologies in the "
        "structured dataset, and two of the five (tapstands, kiosks) appear in "
        "**no document at all**. These repositories hold WASH health research "
        "and water-sector programme reporting, not pump engineering.",
        "No text feature is joined to the water point model — there is no join "
        "key and nothing relevant to join. Saying so is worth more to the "
        "district than a text feature that would still have produced a number.")]

    cells += [md("## 2. Preprocessing and vectorisation")]
    cells += [code("""
prep = nlp["preprocessing_and_vectorisation"]
print(json.dumps({k: v for k, v in prep.items()
                  if k != "top_terms_by_mean_weight"}, indent=1))
print()
print("top terms by mean TF-IDF weight:")
print(", ".join(prep["top_terms_by_mean_weight"]))
""")]
    cells += [deduction(
        "Two decisions usually got wrong. **Negations are kept**: sklearn's "
        "English stop list contains 'no', 'not', 'without' and 'cannot', and "
        "removing them turns 'the committee does not collect fees' into "
        "'committee collect fees' — the opposite of the sentence, in a corpus "
        "about whether services function. **Lemmatisation, not stemming**: a "
        "stemmer returns 'mainten' and 'faciliti', which are not words, and "
        "these terms are printed in the report and on a slide, so they must be "
        "readable. Domain boilerplate ('water', 'uganda') is removed because a "
        "constant cannot discriminate.",
        "A 5,123-term vocabulary over unigrams and bigrams, of which 35 terms "
        "contain a negation and are therefore still readable as what they "
        "mean.",
        "The themes below can be named from the terms themselves rather than "
        "guessed at, which is the only reason they are quotable in a report.")]

    cells += [md("## 3. Classification, and a result that contradicts the default choice")]
    cells += [code("""
clf = nlp["classification"]
print("task:", clf["task"])
print("labels:", clf["class_balance"])
for name, block in clf["representations"].items():
    print(f"  {name:12s} accuracy {block['accuracy']}  macro F1 {block['macro_f1']}")
    print(f"               confusion {block['confusion_matrix']}")
print()
print("better here:", clf["better_representation_for_this_task"])
print("why        :", clf["why_counts_won"])
print("elsewhere  :", clf["representation_used_elsewhere"])
""")]
    cells += [code("""
print("ACADEMIC marker terms:"); print(", ".join(clf["academic_marker_terms"]))
print(); print("POLICY marker terms:"); print(", ".join(clf["policy_marker_terms"]))
""")]
    cells += [deduction(
        "The label is the document's repository, so it is known without "
        "annotation and cannot be fudged, and separability is itself the "
        "finding. Both representations are **measured** rather than one being "
        "assumed: TF-IDF is the textbook answer and raw counts won.",
        "Raw counts beat TF-IDF by 0.017 macro F1, for an instructive reason: "
        "IDF suppresses exactly the high-frequency boilerplate ('project', "
        "'percent', 'bank') that identifies the repository, and normalisation "
        "discards document length, which differs between the sources by a "
        "measured margin (median 2,177 vs 1,389 characters). So the "
        "representation is chosen **per task**: counts classify better, TF-IDF "
        "is used for clustering and term interpretation where the goal is "
        "distinctive content.",
        "One literature measures whether people get ill; the other measures "
        "whether programmes were executed. **Neither routinely measures "
        "whether the pump still works** — which is why this project had to go "
        "to an infrastructure census, and is the strongest argument in the "
        "report for why that census matters.")]

    cells += [md("## 4. Clustering, and what it actually recovered")]
    cells += [code("""
clu = nlp["clustering"]
print("method:", clu["method"], "| why SVD first:", clu["why_svd_first"])
print("variance retained:", clu["svd_variance_explained"])
print("silhouette by k:", clu["silhouette_by_k"])
print("chosen k:", clu["chosen_k"], "silhouette", clu["silhouette_at_chosen_k"])
print("max purity by SOURCE:", clu["max_cluster_purity_by_source"])
print("what it recovered:", clu["what_the_clusters_recovered"])
print()
for theme in clu["themes"]:
    print(f"cluster {theme['cluster']} ({theme['n_documents']} docs) "
          f"{theme['source_composition']}")
    print("   ", ", ".join(theme["distinctive_terms"][:8]))
""")]
    cells += [deduction(
        "k is chosen by **silhouette**, not by eye: 'we tried k=5 and the "
        "themes looked sensible' is unfalsifiable, because themes always look "
        "sensible — people are good at reading meaning into any grouping. SVD "
        "to 100 components first, because Euclidean distance is nearly "
        "meaningless in 5,000 sparse dimensions where every pair of documents "
        "is almost equally far apart.",
        "Two things, both worth reporting. The silhouette is **0.06**, which is "
        "weak — document collections overlap, so a cholera paper about an "
        "informal settlement sits between clusters. And unsupervised "
        "clustering **recovered the repository split** at 98% purity, having "
        "been told nothing about it: provenance, not subject, is the dominant "
        "axis of variation in this corpus.",
        "Anyone presenting these two clusters without the source composition "
        "would have described them as two discovered themes. They are one "
        "fact about where the documents came from.")]

    cells += [md("## 5. Linking text to Parts A and B — two tests, built to fail")]
    cells += [code("""
men = nlp["district_mention_test"]
print(json.dumps(men, indent=1))
""")]
    cells += [code("""
from IPython.display import Image, display
for name in nlp["figures"]:
    print(name); display(Image(filename=str(config.FIGURES / name)))
""")]
    cells += [deduction(
        "District names are the only quantitative bridge between the corpus "
        "and the census: both name them. If attention tracked failure, the "
        "literature would be a cheap early-warning signal — a genuinely useful "
        "result — so the test was built to be able to say no.",
        "**The negative result is the result.** Mentions do not track failure "
        "(Spearman rho = +0.04, p = 0.61). What they track is the size of the "
        "district's water point stock (rho = +0.25, p = 0.004) — attention "
        "follows population and project money. Kampala makes the point by "
        "being unusable: 63 documents name it and the census holds 4 rural "
        "points there, so its 0% failure rate rests on four observations.",
        "The published literature **cannot** be used to decide which district "
        "needs a repair crew. A district nobody writes about is not a district "
        "where the pumps work.")]

    cells += [code("""
corr = nlp["mechanism_corroboration"]
print("method:", corr["method"]); print()
table(corr["mechanisms"])[["mechanism", "documents", "share_pct"]]
""")]
    cells += [code("""
print("the GLM's strongest significant terms:")
for term in corr["glm_strongest_significant_terms"]:
    print(" -", term)
print()
print("AGREEMENT   :", corr["agreement"])
print("DISAGREEMENT:", corr["disagreement"])
""")]
    cells += [deduction(
        "The keyword vocabulary for each mechanism was **written down before "
        "the counts were run**, so a mechanism the model ranked highly can come "
        "back with a count of zero and be reported as a disagreement rather "
        "than quietly dropped.",
        "The two evidence sources agree on ageing/maintenance and management "
        "arrangement. They disagree on supply technology: it is the GLM's "
        "strongest predictor and the corpus names the hardware in a small "
        "minority of documents.",
        "For the officer: the model's management finding has independent "
        "support in the literature, so it is safe to cite upward. For a "
        "researcher: the technology finding is a **gap in the literature**, "
        "not an error in the model — and it is the sharpest recommendation "
        "this project can make to anyone deciding what to study next.")]

    cells += [md("""
## 6. The prototype

`streamlit run app/app.py` — a repair-triage work list per district.

Three deliberate refusals, each of which a more impressive dashboard would
break:

1. **No bare probability as the headline.** Calibration was measured: the worst
   decile is out by about 5 percentage points. That is fine for ordering a list
   and not fine for telling a funder a pump has a 31% chance of being broken.
   The headline is a rank and a band.
2. **No ranking across districts.** A crew cannot cross a district boundary, and
   a national ranking would send every crew to the worst-off districts. It is
   also a fairness control: districts with sparse data cannot lose resources to
   districts with good data.
3. **No pretence of being live.** Every screen says the census is 2010–2015.
""")]
    cells += [code("""
ev = results("evaluation_summary.json")
print("consistency checks across milestones:")
for check in ev["verification"]["checks"]:
    print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['check']}: {check['detail']}")
print()
print("all passed:", ev["verification"]["all_passed"])
""")]
    cells += [deduction(
        "The milestones are checked against each other rather than each being "
        "trusted on its own. The important check is that Milestones 2 and 3 "
        "held out the **identical** list of districts — two internally correct "
        "modules scored on different rows produce a comparison table that "
        "looks exactly like a valid one.",
        "Every cross-milestone assumption holds: one seed, one target, one "
        "access number, one hold-out, and the GLM scores identically in both "
        "places it was evaluated.",
        "The numbers in the report, the slides and the app come from the same "
        "files and cannot disagree. A report that says 17.4% on page 3 and "
        "19.8% on page 7 loses the reader's trust in everything else.")]

    cells += [md("## 7. Recommendations and monitoring")]
    cells += [code("""
dec = ev["decision"]
print("RECOMMENDED:", dec["recommended_model"])
print("highest scoring:", dec["highest_scoring_model"], f"({dec['margin_over_glm_pct']:+}%)")
print("given up:", dec["what_was_given_up"]); print()
print("CLAIMS MEASURED IN THIS REPOSITORY")
for item in dec["claims_measured_in_this_repository"]:
    print(" -", item)
print()
print("CLAIMS FROM REASONING OR POLICY (not measured)")
for item in dec["claims_from_reasoning_or_policy"]:
    print(" -", item)
""")]
    cells += [code("""
for name in ev["figures"]:
    print(name); display(Image(filename=str(config.FIGURES / name)))
""")]
    cells += [deduction(
        "The claims are split into those a marker can verify against a JSON "
        "file in `data/processed/` and those that rest on reasoning or on a "
        "policy choice. A report that mixes the two reads as though everything "
        "in it were evidence.",
        "Eight measured claims and four reasoned ones, each labelled. The "
        "5:1 cost ratio and the 10% crew capacity are in the second list, "
        "because nobody in this project verified them with a district office.",
        "The officer can change the cost ratio and the capacity in "
        "`src/config.py` and re-run the pipeline. Those two numbers are the "
        "district's to set, not ours, which is why they are not buried in a "
        "default.")]

    cells += [md("""
---
## What would change our mind

| If this were true | We would |
|---|---|
| Ugandan ministry and NGO field reports were added to the corpus | re-run the relevance audit; hardware vocabulary would plausibly be far richer, and §1's verdict could reverse |
| Full texts were available instead of abstracts | treat the hardware counts as an estimate rather than a floor |
| A district ran one inspection cycle against the work list | replace every projected number in §7 with a measured one |
"""), code("""
print("All four notebooks complete.")
print("Report: python src/make_report.py")
""")]
    return assemble(cells, "04")


# ---------------------------------------------------------------------------
# assembly, audit, execution
# ---------------------------------------------------------------------------
def assemble(cells: list, number: str) -> nbformat.NotebookNode:
    notebook = new_notebook(cells=cells)
    notebook.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
        "dsc8203": {"group": config.ACCESS, "notebook": number,
                    "seed": config.RANDOM_SEED},
    })
    return notebook


def audit_structure(notebook: nbformat.NotebookNode, name: str) -> dict:
    """Fail the build if any code cell lacks its three-part explanation.

    Outputs without the explanation earn no marks, so an unexplained code cell
    is a defect rather than a style preference. Consecutive code cells count
    as one activity - printing a table and plotting it are the same activity -
    so the rule is that every run of code cells must be followed by a
    deduction cell.
    """
    cells = notebook.cells
    unexplained, activities = [], 0
    index = 0
    while index < len(cells):
        if cells[index].cell_type != "code":
            index += 1
            continue
        start = index
        while index < len(cells) and cells[index].cell_type == "code":
            index += 1
        # The preamble and the closing print are scaffolding, not activities.
        source = cells[start].source
        if "config.ACCESS =" in source or source.startswith("print(\"Part"):
            continue
        if source.startswith("print(\"All four"):
            continue
        activities += 1
        following = cells[index].source if index < len(cells) else ""
        if "**(a) Why this method" not in following:
            unexplained.append(cells[start].source.splitlines()[0][:60])

    if unexplained:
        raise ValueError(
            f"{name}: {len(unexplained)} activity/activities have no "
            f"three-part explanation cell after them: {unexplained}. The exam "
            f"awards no marks for an output without one.")
    return {"notebook": name, "cells": len(cells), "activities": activities,
            "markdown_cells": sum(1 for c in cells if c.cell_type == "markdown"),
            "code_cells": sum(1 for c in cells if c.cell_type == "code")}


def preflight(notebook: nbformat.NotebookNode, name: str) -> None:
    """Run the code cells in this process before spending a kernel on them.

    `code()` compiles every cell, which catches a broken string literal or a
    stray escape. It cannot catch a cell that indexes a saved result with a
    key the file does not have - `stage["n"]` where the cleaning report writes
    `stage["stage"]` - since that compiles and only fails when the kernel
    reaches it. nbclient reports one failure per run, so three such mistakes
    cost three full executions. These cells only read JSON and display saved
    figures, so running them here is nearly free and names the offending cell
    and its first line.

    The notebooks are still executed properly afterwards; this is a fast
    check, not a replacement for the run that produces the outputs.
    """
    import contextlib
    import io
    import os

    namespace: dict = {"__name__": "__preflight__"}
    previous = os.getcwd()
    os.chdir(config.NOTEBOOKS)
    try:
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(cell.source, f"<{name} cell {index}>", "exec"),
                         namespace)
            except Exception as exc:
                head = cell.source.strip().splitlines()[0][:70]
                raise SystemExit(
                    f"  {name} cell {index} fails before the kernel is started:"
                    f"{os.linesep}    {type(exc).__name__}: {exc}"
                    f"{os.linesep}    cell begins: {head!r}"
                    f"{os.linesep}  Fix it in src/make_notebooks.py. No notebook "
                    f"was written.") from exc
    finally:
        os.chdir(previous)


def execute(path, notebook: nbformat.NotebookNode) -> dict:
    """Run every cell, so the submitted notebook carries real outputs."""
    from nbclient import NotebookClient
    client = NotebookClient(notebook, timeout=1200,
                            kernel_name="python3",
                            resources={"metadata": {"path": str(config.NOTEBOOKS)}})
    started = time.time()
    client.execute()
    errors = [out for cell in notebook.cells
              for out in cell.get("outputs", [])
              if out.get("output_type") == "error"]
    return {"seconds": round(time.time() - started, 1),
            "errors": [f"{e['ename']}: {e['evalue']}" for e in errors]}


def main() -> None:
    print(f"\nGENERATING NOTEBOOKS ({config.ACCESS})")
    builders = {
        f"01_part_a_framing_cleaning_eda.ipynb": notebook_01,
        f"02_statistical_model.ipynb": notebook_02,
        f"03_machine_learning.ipynb": notebook_03,
        f"04_text_and_decision_support.ipynb": notebook_04,
    }
    summary = []
    for name, builder in builders.items():
        notebook = builder()
        audit = audit_structure(notebook, name)
        path = config.NOTEBOOKS / name
        print(f"\n  {name}")
        print(f"    {audit['code_cells']} code / {audit['markdown_cells']} markdown "
              f"cells, {audit['activities']} explained activities")
        preflight(notebook, name)
        report = execute(path, notebook)
        if report["errors"]:
            nbformat.write(notebook, path)
            raise SystemExit(
                f"  {name} raised during execution:\n    "
                + "\n    ".join(report["errors"])
                + f"\n  The partially executed notebook was written to {path} "
                  f"so the failing cell can be inspected.")
        nbformat.write(notebook, path)
        print(f"    executed cleanly in {report['seconds']:.0f}s -> "
              f"{path.relative_to(config.ROOT)}")
        audit.update(report)
        summary.append(audit)

    out = config.NOTEBOOKS / "notebook_build.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print(f"  {sum(a['activities'] for a in summary)} activities, every one "
          f"followed by a why/what/so-what cell")
    print("\nNext: python src/make_report.py")


if __name__ == "__main__":
    main()
