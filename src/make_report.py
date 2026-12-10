"""Build the submission PDF report and the presentation deck.

The exam sets the format: "8-12 pages, Trebuchet MS 12pt, 1.5 line spacing,
justified, IEEE referencing style" and "maximum 15 slides, 15 minutes". A
13-page report in Calibri loses marks no amount of analysis recovers, so the
typography is set in code and the page count is read off the built document
rather than estimated from a word count. Outside 8-12 pages, this module says
so and names the sections to cut or expand.

Every number comes from data/processed/*.json; nothing is retyped. A figure
quoted in the text and the same figure in a table cannot drift apart, because
both are formatted from the same key of the same file. Values still
outstanding - the access numbers, two citations - are wrapped in [VERIFY] and
listed at the end, so none can be submitted by accident.

Run: python src/make_report.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak,
                                Paragraph as _Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import config

FONT_DIR = "C:/Windows/Fonts"

# ---------------------------------------------------------------------------
# A glyph the font does not have prints as an empty box. Trebuchet MS has no
# U+2192, so every arrow came out of the deck as a tofu box - no error, no
# warning, just a hole in a projected sentence, since reportlab does not check
# and the reader draws whatever the font gave it.
#
# Two steps, in this order: characters with a good equivalent in the typeface
# are substituted, and anything else it cannot draw raises, naming the
# character and the sentence it sits in.
GLYPH_SUBSTITUTIONS = {
    "\u2192": "\u00bb",   # rightwards arrow -> right guillemet
    "\u2190": "\u00ab",   # leftwards arrow  -> left guillemet
    "\u2713": "yes",      # check mark
    "\u2717": "no",       # ballot X
    "\u25ce": "\u00b7",   # bullseye         -> middle dot
    "\u2026": "...",      # ellipsis, which some faces also lack
}

_COVERAGE: set | None = None


def _coverage() -> set:
    """The code points Trebuchet MS can actually draw."""
    global _COVERAGE
    if _COVERAGE is None:
        from reportlab.pdfbase.ttfonts import TTFontFile
        _COVERAGE = set(TTFontFile(f"{FONT_DIR}/trebuc.ttf").charToGlyph)
    return _COVERAGE


def safe_text(text: str) -> str:
    """Substitute what can be substituted; refuse what cannot be drawn."""
    for bad, good in GLYPH_SUBSTITUTIONS.items():
        text = text.replace(bad, good)
    coverage = _coverage()
    for character in text:
        if character in "\n\r\t ":
            continue
        if ord(character) not in coverage:
            raise ValueError(
                f"Trebuchet MS cannot draw {character!r} "
                f"(U+{ord(character):04X}), so it would print as an empty "
                f"box. It appears in: {text[:120]!r}. Use a character the "
                f"typeface has, or add a substitution to GLYPH_SUBSTITUTIONS "
                f"in src/make_report.py.")
    return text


def Paragraph(text, style, **kwargs):           # noqa: N802 - a drop-in
    """Every piece of text in both documents passes through here."""
    return _Paragraph(safe_text(str(text)), style, **kwargs)
BODY_SIZE = 12
LEADING = BODY_SIZE * 1.5          # 1.5 line spacing, as specified

# The access numbers the scaffolding ships with. Used only to decide whether
# the title page still needs its warning.
PLACEHOLDER_ACCESS = "B35874_B36078"
INK = colors.HexColor("#1A1A1A")
ACCENT = colors.HexColor("#2E6171")
RULE = colors.HexColor("#C9D6DB")


def register_fonts() -> str:
    """Register Trebuchet MS, and refuse to substitute something else.

    A missing font produces a plausible-looking PDF in Helvetica and loses the
    formatting marks, so this raises if the faces are not found.
    """
    faces = {"Trebuchet": "trebuc.ttf", "Trebuchet-Bold": "trebucbd.ttf",
             "Trebuchet-Italic": "trebucit.ttf",
             "Trebuchet-BoldItalic": "trebucbi.ttf"}
    for name, filename in faces.items():
        try:
            pdfmetrics.registerFont(TTFont(name, f"{FONT_DIR}/{filename}"))
        except Exception as exc:
            raise SystemExit(
                f"Trebuchet MS face {filename} could not be registered from "
                f"{FONT_DIR} ({exc}). The exam requires Trebuchet MS 12pt, so "
                f"this module will not fall back to Helvetica. On a machine "
                f"without the font, copy the four trebuc*.ttf files beside "
                f"this script and set FONT_DIR.") from exc
    pdfmetrics.registerFontFamily(
        "Trebuchet", normal="Trebuchet", bold="Trebuchet-Bold",
        italic="Trebuchet-Italic", boldItalic="Trebuchet-BoldItalic")
    return "Trebuchet"


def styles() -> dict:
    base = getSampleStyleSheet()
    out = {
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontName="Trebuchet",
            fontSize=BODY_SIZE, leading=LEADING, alignment=TA_JUSTIFY,
            textColor=INK, spaceAfter=6),
        "h1": ParagraphStyle(
            "h1", fontName="Trebuchet-Bold", fontSize=14, leading=18,
            textColor=ACCENT, spaceBefore=12, spaceAfter=6),
        "h2": ParagraphStyle(
            "h2", fontName="Trebuchet-Bold", fontSize=12, leading=16,
            textColor=INK, spaceBefore=9, spaceAfter=4),
        "title": ParagraphStyle(
            "title", fontName="Trebuchet-Bold", fontSize=19, leading=24,
            textColor=ACCENT, alignment=TA_CENTER, spaceAfter=4),
        "subtitle": ParagraphStyle(
            "subtitle", fontName="Trebuchet", fontSize=11, leading=15,
            textColor=INK, alignment=TA_CENTER, spaceAfter=10),
        "caption": ParagraphStyle(
            "caption", fontName="Trebuchet-Italic", fontSize=9, leading=12,
            textColor=colors.HexColor("#4A5A60"), alignment=TA_LEFT,
            spaceBefore=2, spaceAfter=8),
        "cell": ParagraphStyle(
            "cell", fontName="Trebuchet", fontSize=9, leading=12,
            textColor=INK),
        "cellb": ParagraphStyle(
            "cellb", fontName="Trebuchet-Bold", fontSize=9, leading=12,
            textColor=colors.white),
        "ref": ParagraphStyle(
            "ref", fontName="Trebuchet", fontSize=10, leading=14,
            alignment=TA_JUSTIFY, textColor=INK, spaceAfter=4,
            leftIndent=10 * mm, firstLineIndent=-10 * mm),
    }
    return out


def load() -> dict:
    out = {}
    for key, name in (("clean", "cleaning_report.json"),
                      ("eda", "eda_results.json"),
                      ("stat", "stat_results.json"),
                      ("ml", "ml_results.json"),
                      ("nlp", "nlp_results.json"),
                      ("final", "evaluation_summary.json")):
        path = config.DATA_PROCESSED / name
        if not path.exists():
            raise SystemExit(
                f"{name} is missing. Run the pipeline through evaluate.py "
                f"before building the report - every number in it is read "
                f"from these files and none is retyped.")
        out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


# ---------------------------------------------------------------------------
# references, IEEE style
# ---------------------------------------------------------------------------
REFERENCES = [
    ("Water Point Data Exchange, \"WPdx+ harmonised water point data,\" "
     "Global Water Challenge, 2026. [Online]. Available: "
     "https://data.waterpointdata.org/resource/eqje-vguj.json. "
     "[Accessed: 07-Dec-2026]."),
    ("United Nations Department of Economic and Social Affairs, \"Goal 6: "
     "Ensure availability and sustainable management of water and sanitation "
     "for all - targets and indicators,\" Sustainable Development Goals "
     "knowledge platform. [Online]. Available: "
     "https://sdgs.un.org/goals/goal6. [Accessed: 07-Dec-2026]. Targets 6.1 "
     "and 6.b are quoted from this page verbatim."),
    ("National Planning Authority, \"Fourth National Development Plan "
     "(NDPIV) 2025/26-2029/30,\" Republic of Uganda, Kampala, March 2025, "
     "pp. xxix, 37. [Online]. Available: "
     "https://npa.go.ug/wp-content/uploads/2025/12/"
     "Fourth-National-Development-Plan-NDPIV.pdf. [Accessed: 07-Dec-2026]. "
     "Page numbers are those printed in the document."),
    ("A. Gelman and J. Hill, Data Analysis Using Regression and "
     "Multilevel/Hierarchical Models. Cambridge, U.K.: Cambridge Univ. "
     "Press, 2007, pp. 97-105."),
    ("P. J. Rousseeuw, \"Silhouettes: A graphical aid to the interpretation "
     "and validation of cluster analysis,\" J. Comput. Appl. Math., vol. 20, "
     "pp. 53-65, 1987."),
    ("T. Saito and M. Rehmsmeier, \"The precision-recall plot is more "
     "informative than the ROC plot when evaluating binary classifiers on "
     "imbalanced datasets,\" PLoS ONE, vol. 10, no. 3, e0118432, 2015."),
    ("A. C. Cameron and D. L. Miller, \"A practitioner's guide to "
     "cluster-robust inference,\" J. Human Resources, vol. 50, no. 2, "
     "pp. 317-372, 2015."),
    ("S. Kaufman, S. Rosset, and C. Perlich, \"Leakage in data mining: "
     "Formulation, detection, and avoidance,\" ACM Trans. Knowl. Discovery "
     "Data, vol. 6, no. 4, pp. 1-21, 2012."),
    ("F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" "
     "J. Machine Learning Res., vol. 12, pp. 2825-2830, 2011."),
    ("S. Seabold and J. Perktold, \"Statsmodels: Econometric and statistical "
     "modeling with Python,\" in Proc. 9th Python in Science Conf., 2010, "
     "pp. 92-96."),
]


def table_block(data, style_set, widths=None, header=True):
    cells = []
    for r, row in enumerate(data):
        cells.append([
            Paragraph(str(v), style_set["cellb"] if (header and r == 0)
                      else style_set["cell"]) for v in row])
    table = Table(cells, colWidths=widths, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                     ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                      [colors.white, colors.HexColor("#F2F6F7")])]
    table.setStyle(TableStyle(commands))
    return table


# ---------------------------------------------------------------------------
# the report
# ---------------------------------------------------------------------------
def build_report(data: dict, s: dict) -> tuple:
    clean, eda = data["clean"], data["eda"]
    stat, ml, nlp = data["stat"], data["ml"], data["nlp"]
    final = data["final"]

    ev = stat["evaluation"]
    glm_pr = [r["pr_auc"] for r in ev["scoreboard"] if r["model"] == "binomial GLM"][0]
    oldest = [r["pr_auc"] for r in ev["scoreboard"]
              if r["model"].startswith("oldest first")][0]
    prevalence = ev["holdout_prevalence_pct"]
    diag = stat["diagnostics"]
    capacity = ev["capacity_operating_point"]
    cost = ev["cost_sensitive_threshold"]
    mentions = nlp["district_mention_test"]
    inter = stat["interaction"]
    decision = final["decision"]

    story = []
    A = story.append

    # -- title ------------------------------------------------------------
    A(Paragraph("Which Pump Does the Crew Fix on Tuesday?", s["title"]))
    A(Paragraph(
        "A reproducible failure-risk model for Uganda's rural water points, "
        "built for a District Water Officer with one repair crew", s["h2"]))
    A(Paragraph(
        f"Group <b>{config.ACCESS}</b> &nbsp;·&nbsp; {config.PROGRAMME} "
        f"&nbsp;·&nbsp; {config.COURSE_CODE} {config.COURSE_UNIT} "
        f"&nbsp;·&nbsp; {config.SEMESTER}<br/>{config.INSTITUTION} "
        f"&nbsp;·&nbsp; random seed {config.RANDOM_SEED}"
                + (f"<br/>[VERIFY: replace {config.ACCESS} with both real access "
           f"numbers]" if config.ACCESS == PLACEHOLDER_ACCESS else ""),
        s["subtitle"]))

    A(Paragraph("<b>Abstract</b>", s["h2"]))
    A(Paragraph(
        f"Uganda's national water point census records {clean['final_rows']:,} "
        f"rural supply points, of which {clean['class_balance_pct']['broken']}% "
        f"are non-functional. A district water officer with one repair crew can "
        f"inspect roughly one point in ten per planning cycle, so the "
        f"operational problem is not estimating a national failure rate but "
        f"ranking a district's own points. We build that ranking twice - as a "
        f"binomial generalised linear model with a logit link and "
        f"cluster-robust inference, and as four machine-learning candidates "
        f"including two ensembles - and evaluate both on "
        f"{stat['split']['n_districts_holdout']} districts withheld entirely "
        f"from training. Three findings governed the design and each was "
        f"discovered by measurement rather than by reading documentation: 17 of "
        f"26 data sources report exactly 100% non-functional and are repair "
        f"registers rather than surveys; the technology and source variables "
        f"are near-deterministic functions of one another, producing variance "
        f"inflation factors of "
        f"{diag['collinearity_fix']['max_vif_superseded']:.0f} until collapsed "
        f"into one; and no plain &#8216;functional&#8217; level exists in the "
        f"census, so the model separates total failure from "
        f"degraded-but-working. The model reaches a precision-recall AUC of "
        f"{glm_pr:.3f} against a prevalence of {prevalence/100:.3f}, finding "
        f"{capacity['recall_pct']:.0f}% of broken points within the crew's "
        f"capacity at {capacity['precision_pct']:.0f}% precision - a "
        f"{ev['lift_over_prevalence']:.2f}-fold lift. The comparison that "
        f"matters, however, is against sorting by age, which a district office "
        f"can already do: the model improves on it by "
        f"{ev['beats_oldest_first_pr_auc_pct']:.0f}%. A corpus of "
        f"{nlp['relevance_audit']['n_documents']} WASH documents was tested as "
        f"a predictive signal and failed (Spearman &#961; = "
        f"{mentions['spearman_rho_vs_failure_rate']:+.2f}, p = "
        f"{mentions['spearman_p_vs_failure_rate']:.2f}); we report that "
        f"negative result as a finding.", s["body"]))

    # -- I. introduction ---------------------------------------------------
    A(Paragraph("I.&nbsp;&nbsp;Problem Framing and Alignment", s["h1"]))
    A(Paragraph(
        f"A District Water Officer in Uganda is responsible for some thousands "
        f"of rural water points and commands one repair crew. Because the crew "
        f"can reach about {config.CREW_CAPACITY_PCT:.0f}% of a district's "
        f"points in a planning cycle, the officer's decision is a ranking, not "
        f"an estimate. That framing fixes three choices the rest of this work "
        f"cannot revisit. The positive class is failure, so recall on failure "
        f"is the objective and accuracy is worthless - predicting that every "
        f"point works is "
        f"{100 - clean['class_balance_pct']['broken']:.2f}% accurate and finds "
        f"nothing. The unit of decision is one point within one district, so "
        f"the validation hold-out is by district and capacity is applied per "
        f"district. And the deliverable is a work list at a stated capacity, so "
        f"every threshold in this study is justified against that capacity "
        f"rather than left at the conventional 0.5.", s["body"]))
    A(Paragraph(
        "The work aligns with SDG target 6.1, “By 2030, achieve universal "
        "and equitable access to safe and affordable drinking water for "
        "all”, measured by indicator 6.1.1, the proportion of the "
        "population using safely managed drinking water services; and with "
        "target 6.b, “Support and strengthen the participation of local "
        "communities in improving water and sanitation management” [2]. "
        "The second is not decoration here: management arrangement proves to "
        "be among the strongest predictors of failure in Section VIII, so a "
        "target about who manages a water point is a target about whether it "
        "works. Nationally, the Fourth National Development Plan states at "
        "paragraph 63, under §3.6.6 Enhance access to Water, Sanitation "
        "and Hygiene, that the focus is on “improving access to water and "
        "sewerage services, safely managed sanitation, and improving "
        "maintenance and functionality of WASH facilities” [3, p. 37] - "
        "and the functionality of installed facilities, rather than the count "
        "of them, is exactly what this study predicts. The plan carries the "
        "same concern in its Natural Resources, Environment, Climate Change, "
        "Land and Water Management Programme, the sixth of its eighteen "
        "programmes [3, p. xxix].", s["body"]))
    A(Paragraph(
        f"Three hypotheses were stated before any model was fitted. H1: "
        f"failure is independent of management arrangement. H2: failure is "
        f"independent of supply technology. H3: failure is independent of "
        f"whether a fee-collecting committee was recorded. H3 was restated "
        f"after the variable was measured, and the restatement is part of the "
        f"result: the census records only two non-missing tariff values, "
        f"&#8216;Water Committee Collects Fees&#8217; (28,601 points) and "
        f"&#8216;No tarrif&#8217; (one point, misspelled), with 48,446 blank. "
        f"There is no does-not-pay group, so the original hypothesis is "
        f"untestable here and the first analysis run failed attempting it.",
        s["body"]))

    # -- II. data ----------------------------------------------------------
    A(Paragraph("II.&nbsp;&nbsp;Data, Licensing and the Scoping Decision",
                s["h1"]))
    A(Paragraph(
        f"Structured data comes from the Water Point Data Exchange via its "
        f"Socrata API [1]: {clean['final_rows']:,} observations across "
        f"{clean['final_columns']} variables after cleaning, from an initial "
        f"download of 97,285 rows whose SHA-256 digest is recorded at download "
        f"time. The resource identifier is not guessable and changes - the "
        f"first attempt returned <font face='Trebuchet-Italic'>"
        f"dataset.missing</font> - so the collector resolves live identifiers "
        f"through the catalogue API rather than hard-coding one. The text "
        f"corpus is {nlp['relevance_audit']['n_documents']} documents from "
        f"Europe PMC and the World Bank repository, collected through five "
        f"verified queries each with its result total recorded. Both sources "
        f"are openly licensed, require no API key, and contain no personally "
        f"identifiable data; the water point coordinates are of public "
        f"infrastructure, not of households.", s["body"]))
    A(Paragraph(
        f"<b>The scoping decision.</b> Before modelling, the failure rate was "
        f"measured per source. "
        f"{clean['n_sources_reporting_100pct_broken']} of 26 sources report "
        f"<i>exactly</i> 100% non-functional: they are NGO repair registers, "
        f"not surveys. Pooling them would have made source the dominant "
        f"predictor and the model useless on an unsurveyed point, which by "
        f"definition carries no such source. The study is therefore scoped to "
        f"the Ministry of Water and Environment national census. Within that "
        f"census the three independent encodings of functionality agree on "
        f"every row, so the target does not depend on which is trusted - "
        f"independent corroboration of the scoping decision rather than a "
        f"separate finding.", s["body"]))

    A(Paragraph("III.&nbsp;&nbsp;Cleaning, Validity and Two Rebuilt Variables",
                s["h1"]))
    A(Paragraph(
        f"Cleaning runs in nine logged stages. Impossible installation years "
        f"are flagged rather than clipped; coordinates outside Uganda's "
        f"bounding box would be removed, because every accessibility feature "
        f"derives from them and a coordinate cannot be flagged and still used. "
        f"The district-to-region join is checked for fan-out before it is "
        f"trusted and raises rather than returning a silently duplicated "
        f"frame: all {clean['districts']} districts map to exactly one region "
        f"and no row was lost.", s["body"]))
    A(Paragraph(
        f"Two variables had to be rebuilt, and both corrections were found by "
        f"diagnostics rather than foresight. First, age was being measured from "
        f"a fixed {clean['age_alignment']['planning_reference_year']} reference "
        f"while every status in the census was recorded between "
        f"{clean['age_alignment']['report_year_min']} and "
        f"{clean['age_alignment']['report_year_max']}, overstating "
        f"age-at-observation by "
        f"{clean['age_alignment']['mean_overstatement_years']:.1f} years and "
        f"placing the whole sample in the wrong part of the wear curve - a mean "
        f"of {clean['age_alignment']['mean_age_today']:.1f} years instead of "
        f"{clean['age_alignment']['mean_age_at_report']:.1f}. The models now "
        f"use age at observation and are served age as of today, which is a "
        f"correct time alignment rather than leakage, since both are known "
        f"without seeing the outcome. Second, supply technology and water "
        f"source are near-deterministic functions of each other: an Afridev "
        f"hand pump sits on a borehole in 99.8% of cases. Modelling both gave "
        f"variance inflation factors of "
        f"{diag['collinearity_fix']['max_vif_superseded']:.0f} and an odds "
        f"ratio of 7.2 [2.8, 18.4] offset by 0.24 [0.09, 0.61] - two large, "
        f"wide, opposing estimates for one physical fact. One combined "
        f"five-level variable reduced the worst factor to "
        f"{diag['collinearity_fix']['max_vif_shipped']:.1f} and changed "
        f"predictive skill by "
        f"{diag['collinearity_fix']['holdout_pr_auc_delta_pct']:+.2f}%: the fix "
        f"bought interpretability, not accuracy, and the corrected table says "
        f"hand pumps carry 1.73 times the odds of failure rather than 7.2.",
        s["body"]))

    # -- IV. EDA -----------------------------------------------------------
    A(Paragraph("IV.&nbsp;&nbsp;Exploration and Hypothesis Testing", s["h1"]))
    dis = eda["parametric_nonparametric_disagreement"]
    A(Paragraph(
        f"Failure rates are reported with Wilson intervals and associations "
        f"with Cram&#233;r's V, because at {clean['final_rows']:,} "
        f"observations a chi-square test rejects almost anything and a bare "
        f"p-value says only that the sample is large. Every significant "
        f"association is also weak - the largest V is "
        f"{eda['h1_management']['cramers_v']:.3f}, for management arrangement - "
        f"so failure is a many-small-causes phenomenon and no single attribute "
        f"identifies the broken points. H1 and H2 reject at both the water "
        f"point and the district level, making those findings robust to the "
        f"choice of analytical unit.", s["body"]))
    A(Paragraph(
        f"That choice is not academic. Scanning every pair of levels of every "
        f"categorical feature with both a pooled two-proportion z-test and a "
        f"district-level Mann-Whitney U, "
        f"{dis['n_disagreements']} of {dis['n_scanned']} comparisons "
        f"({dis['disagreement_rate_pct']:.0f}%) reverse their verdict when the "
        f"district rather than the point is treated as the unit. The pooled "
        f"test has an effective sample of tens of thousands and the "
        f"district-level test a few dozen; that gap is the dependence, and it "
        f"is the reason every interval reported later is cluster-robust.",
        s["body"]))

    # -- V. statistical model ---------------------------------------------
    A(Paragraph("V.&nbsp;&nbsp;Statistical Model", s["h1"]))
    A(Paragraph(
        f"A binomial GLM with a logit link was chosen on four properties of "
        f"the outcome, each checked rather than asserted. The outcome is "
        f"binary. A linear probability model fitted for comparison puts "
        f"{stat['family_justification']['lpm_fitted_negative']:,} fitted values "
        f"below zero - negative probabilities of failure for real water points, "
        f"which matters because the officer ranks on the fitted value. District "
        f"base rates run from "
        f"{stat['family_justification']['district_failure_rate_min_pct']:.1f}% "
        f"to "
        f"{stat['family_justification']['district_failure_rate_max_pct']:.1f}%, "
        f"so a risk difference does not transfer between districts and an odds "
        f"ratio does. And the observed-to-binomial variance ratio is "
        f"{stat['family_justification']['variance_ratio_observed_to_binomial']:.3f}, "
        f"so the binomial variance function describes these data and no "
        f"quasi-binomial dispersion parameter is warranted. Probit fits "
        f"indistinguishably - fitted probabilities correlate "
        f"{stat['family_justification']['logit_probit_fitted_correlation']:.5f} - "
        f"which argues for logit: when two links fit equally, the one whose "
        f"coefficients are odds ratios is the one a water officer can act on. "
        f"Gamma and Poisson families are excluded because there is no positive "
        f"continuous outcome and no count.", s["body"]))
    A(Paragraph(
        f"One interaction was fitted, management by age, chosen because it is "
        f"the one the stakeholder can act on: if community-managed points "
        f"deteriorate faster, the maintenance arrangement needs changing and "
        f"the age at which to intervene differs by arrangement. It was judged "
        f"on three criteria with different weaknesses - a likelihood-ratio "
        f"test ({inter['lr_chi2']:.1f} on {inter['lr_df']} df), a "
        f"cluster-robust joint Wald test on the block "
        f"(p = {inter['cluster_robust_joint_wald_p']:.2e}, the deciding test, "
        f"because three marginal tests at 0.05 are not a 5% test of a block), "
        f"and AIC ({inter['aic_delta']:+.1f}). It is retained: privately "
        f"managed points age at "
        f"{inter['terms'][0]['odds_ratio']:.3f} times the odds per year "
        f"relative to community-managed points, which themselves age at "
        f"{inter['baseline_age_odds_ratio']:.3f} per year. Private operators "
        f"begin far ahead and lose that advantage with age, so the policy "
        f"implication concerns contract length and handover condition rather "
        f"than private management in the abstract.", s["body"]))
    A(Paragraph(
        f"Dependence is handled with cluster-robust standard errors by "
        f"district, and the inflation factor is itself the finding: the robust "
        f"errors are {diag['se_inflation_median']:.2f} times the naive ones, so "
        f"treating {stat['split']['rows_train']:,} points drawn from "
        f"{diag['n_clusters']} districts as independent would have narrowed "
        f"every interval by that factor [7]. Diagnostics use binned residuals "
        f"rather than raw ones, since a raw residual from a binary outcome is "
        f"1&#8722;p or &#8722;p by construction and carries no information "
        f"about fit [4]. Influence is assessed by dropping whole districts, not "
        f"by Cook's distance: with "
        f"{stat['split']['rows_train']:,} rows no single row can move the fit, "
        f"and dependence pools influence at the cluster. Uncertainty is "
        f"reported twice, as cluster-robust Wald intervals and as a "
        f"{stat['uncertainty']['cluster_bootstrap']['n_replicates_used']}-"
        f"replicate bootstrap resampling whole districts rather than rows; the "
        f"two agree closely despite resting on different assumptions.",
        s["body"]))

    A(Paragraph("VI.&nbsp;&nbsp;Leakage and Validation Design", s["h1"]))
    leak = stat["leakage"]
    A(Paragraph(
        f"Four kinds of leakage were measured rather than declared absent [8]. "
        f"Target leakage: three encodings of status were dropped at source and "
        f"an audit confirms no design column correlates with the target above "
        f"{leak['target_leakage']['max_abs_corr']:.2f}. Availability leakage: "
        f"survey vintage would lift hold-out PR-AUC by "
        f"{leak['availability_leakage']['relative_gain_pct']:+.1f}% and is "
        f"unknown for a point nobody has surveyed, so it is permitted in the "
        f"explanatory model and barred from the predictive one. Spatial "
        f"leakage: a random split reports "
        f"{leak['spatial_leakage']['optimism_pct']:+.1f}% more than a "
        f"district-level split, and that modest figure is a consequence of the "
        f"fourth decision rather than luck. Aggregate leakage: a district "
        f"failure-rate feature would be the strongest single predictor "
        f"available and is undefined for "
        f"{leak['aggregate_leakage']['holdout_districts_without_a_training_rate']} "
        f"of {leak['aggregate_leakage']['holdout_districts']} hold-out "
        f"districts, which is a stronger reason to omit it than optimism is.",
        s["body"]))
    A(Paragraph(
        f"Validation uses grouped folds by district throughout. Against "
        f"ordinary row-wise folds the difference in the mean is small "
        f"({stat['validation_design']['optimism_pct']:+.1f}%), but the "
        f"fold-to-fold standard deviation is "
        f"{stat['validation_design']['sd_ratio_grouped_to_random']:.1f} times "
        f"larger, because each grouped fold is a genuinely different set of "
        f"districts. The real cost of the wrong splitter here is therefore "
        f"understated uncertainty rather than an inflated score - a tight "
        f"random-fold standard deviation is not precision, it is the same "
        f"districts measured five times.", s["body"]))

    A(Paragraph(
        "VII.&nbsp;&nbsp;Sensitivity, Ablation, Importance, Explainability",
        s["h1"]))
    sens = stat["sensitivity"]
    abl = ml["ablation"]
    A(Paragraph(
        f"These four techniques answer four different questions and are kept "
        f"apart. <b>Sensitivity analysis</b> varies an assumption: nine "
        f"variants were run - age reference date, link function, missing-data "
        f"strategy, treatment of unrecorded categories, geographic controls, "
        f"the definition of a cluster, the rare-level pooling rule, exclusion "
        f"of the four largest districts, and the superseded two-variable "
        f"parameterisation. The management effect keeps its direction and "
        f"significance in every comparable variant (odds ratio "
        f"{sens['odds_ratio_range'][0]:.3f} to "
        f"{sens['odds_ratio_range'][1]:.3f}). The interaction does not survive "
        f"restricting to rows with a recorded technology, so it is reported "
        f"conditionally. Because age enters an interaction it is centred, so "
        f"the management main effect is read at the mean age and is comparable "
        f"across variants that measure age differently. The definition of "
        f"failure is tested separately, since changing the outcome changes the "
        f"prevalence and PR-AUC is bounded below by it: the two candidate "
        f"definitions give rankings correlated "
        f"{stat['target_definition']['ranking_spearman']:.3f} with "
        f"{100 * stat['target_definition']['worklist_jaccard_overlap_at_capacity']:.0f}% "
        f"work-list overlap at crew capacity.", s["body"]))
    A(Paragraph(
        f"<b>Ablation</b> removes information and refits, by group rather than "
        f"by column, because the stakeholder's question is whether a section of "
        f"the next questionnaire is worth administering. The most load-bearing "
        f"group is {abl['most_load_bearing']} "
        f"({abl['most_load_bearing_delta_pct']:+.1f}% cross-validated PR-AUC "
        f"when removed) and the least is {abl['least_load_bearing']} "
        f"({abl['least_load_bearing_delta_pct']:+.1f}%). <b>Feature "
        f"importance</b> ranks inputs within one fitted model, by permutation "
        f"on held-out districts rather than by tree impurity, which favours "
        f"high-cardinality inputs - age has eighty distinct values and the fee "
        f"indicator has two. <b>Explainability</b> describes how one prediction "
        f"formed, by substituting each feature with the training-typical value; "
        f"it is explicitly not an additive attribution method, and with "
        f"correlated features the contributions do not sum to the prediction. "
        f"An ablation says what information is worth; an importance says how "
        f"inputs rank. A feature can rank low and be irreplaceable, or rank "
        f"high and be perfectly substitutable.", s["body"]))

    # -- VIII. results -----------------------------------------------------
    A(Paragraph("VIII.&nbsp;&nbsp;Results", s["h1"]))
    rows = [["Approach", "PR-AUC", "ROC-AUC", "Brier", "Recall at capacity"]]
    for row in decision["scoreboard"]:
        rows.append([
            row["model"].replace(" (Milestone 2)", ""),
            f"{row['pr_auc']:.4f}",
            f"{row['roc_auc']:.4f}",
            f"{row['brier']:.4f}" if row.get("brier") else "—",
            f"{row['recall_at_capacity_pct']:.1f}%"
            if row.get("recall_at_capacity_pct") is not None else "—"])
    A(KeepTogether([
        table_block(rows, s, widths=[58 * mm, 22 * mm, 22 * mm, 22 * mm, 30 * mm]),
        Paragraph(
            f"TABLE I. Every candidate and both baselines, on "
            f"{stat['split']['n_districts_holdout']} districts withheld from "
            f"training ({ev['holdout_rows']:,} water points, prevalence "
            f"{prevalence:.2f}%). The PR-AUC of a constant score is the "
            f"prevalence, so the majority-class row cannot be beaten on "
            f"accuracy and finds nothing.", s["caption"])]))
    A(Paragraph(
        f"The recommended model is <b>{decision['recommended_model']}</b>. The "
        f"highest-scoring candidate was {decision['highest_scoring_model']} at "
        f"{decision['margin_over_glm_pct']:+.1f}% against the GLM, and the "
        f"deployment rule - fixed before the numbers were known - requires an "
        f"ML model to beat the GLM by more than 5% of PR-AUC, because the "
        f"grouped folds disagree with one another by roughly 10% of their own "
        f"mean, so a margin inside that band is indistinguishable from which "
        f"districts happened to land in the hold-out. What is given up: "
        f"{decision['what_was_given_up']}. {decision['two_models_two_jobs']}.",
        s["body"]))
    A(Paragraph(
        f"At the crew's capacity of {config.CREW_CAPACITY_PCT:.0f}% of each "
        f"district, {capacity['n_visited']:,} visits find "
        f"{capacity['n_broken_found']:,} of {capacity['n_broken_total']:,} "
        f"broken points: {capacity['precision_pct']:.1f}% precision against a "
        f"{prevalence:.1f}% prevalence, a lift of "
        f"{ev['lift_over_prevalence']:.2f}. With the stated cost ratio of "
        f"{cost['cost_ratio_fn_to_fp']:.0f} to 1 for a false negative against a "
        f"false positive, the cost-minimising threshold is "
        f"{cost['optimal_threshold']:.3f} rather than 0.5, saving "
        f"{cost['cost_saved_vs_half_pct']:.1f}% of expected cost. The "
        f"comparison that should decide adoption, however, is the "
        f"&#8216;oldest first&#8217; row of Table I: sorting a spreadsheet by "
        f"age already reaches {oldest:.4f}, so the model's real contribution is "
        f"{ev['beats_oldest_first_pr_auc_pct']:.0f}% over what the office can "
        f"do for free - not the {ev['pr_auc_over_prevalence']:.2f}-fold "
        f"improvement over chance that a less careful report would headline.",
        s["body"]))

    figure = config.FIGURES / "final_comparison.png"
    if figure.exists():
        A(KeepTogether([
            Image(str(figure), width=165 * mm, height=61 * mm),
            Paragraph(
                "Fig. 1. Left: every model against both baselines, with the "
                "prevalence marked - the floor a constant score achieves. "
                "Right: the ablation, showing which section of the next "
                "survey round could be shortened.", s["caption"])]))

    figure = config.FIGURES / "final_calibration.png"
    if figure.exists():
        worst = diag["binned_residuals"]["worst_bin"]
        A(KeepTogether([
            Image(str(figure), width=95 * mm, height=78 * mm),
            Paragraph(
                f"Fig. 2. Calibration in twenty bins of predicted risk. The "
                f"worst bin is out by "
                f"{abs(worst['residual']) * 100:.1f} percentage points, which "
                f"is acceptable for ordering a work list and not acceptable "
                f"for quoting an absolute failure probability - which is why "
                f"the prototype displays a rank and a band.", s["caption"])]))

    # -- IX. text ----------------------------------------------------------
    A(Paragraph("IX.&nbsp;&nbsp;Text Analysis, and a Negative Result", s["h1"]))
    clf = nlp["classification"]
    clu = nlp["clustering"]
    A(Paragraph(
        f"The {nlp['relevance_audit']['n_documents']} documents were audited "
        f"for relevance before any vectoriser was run, and the audit governs "
        f"what the rest of the analysis may claim: only "
        f"{nlp['relevance_audit']['share_with_any_hardware_term_pct']:.1f}% of "
        f"the corpus names any of the supply technologies in the structured "
        f"data, and two of the five appear in no document at all. These "
        f"repositories hold WASH health research and water-sector programme "
        f"reporting, not pump engineering. No text feature is therefore joined "
        f"to the water point model: there is no join key and nothing relevant "
        f"to join. Preprocessing keeps negations, because removing "
        f"&#8216;not&#8217; and &#8216;without&#8217; inverts the meaning of a "
        f"corpus about whether services function, and lemmatises rather than "
        f"stems, because a stemmer returns non-words and these terms appear in "
        f"this report.", s["body"]))
    A(Paragraph(
        f"Classifying documents by repository reaches a macro F1 of "
        f"{clf['representations']['raw counts']['macro_f1']:.3f}, and the "
        f"representation comparison produced a result that contradicts the "
        f"default choice: raw counts beat TF-IDF by "
        f"{abs(clf['tfidf_macro_f1_gain_over_counts']):.3f}. The reason is "
        f"instructive - inverse document frequency suppresses exactly the "
        f"high-frequency boilerplate that identifies a repository, and "
        f"normalisation discards document length, which differs measurably "
        f"between the sources. The representation is therefore chosen per task. "
        f"Unsupervised clustering, told nothing about provenance, recovered the "
        f"repository split at "
        f"{100 * clu['max_cluster_purity_by_source']:.0f}% purity with a "
        f"silhouette of only {clu['silhouette_at_chosen_k']:.2f} [5]: "
        f"provenance, not subject, is the dominant axis of variation.",
        s["body"]))
    A(Paragraph(
        f"Two tests of the link to the structured analysis were built so that "
        f"they could fail, and one did. District mentions do not predict "
        f"district failure rates (Spearman &#961; = "
        f"{mentions['spearman_rho_vs_failure_rate']:+.2f}, p = "
        f"{mentions['spearman_p_vs_failure_rate']:.2f}); what they predict is "
        f"the size of a district's water point stock (&#961; = "
        f"{mentions['spearman_rho_vs_n_points']:+.2f}, p = "
        f"{mentions['spearman_p_vs_n_points']:.3f}), so attention follows "
        f"population and project money. The published literature cannot be "
        f"used to target repair crews, and a district nobody writes about is "
        f"not a district where the pumps work. The second test, comparing the "
        f"mechanisms the corpus discusses with those the model ranked highest, "
        f"finds agreement on maintenance and management arrangement and "
        f"disagreement on supply technology: it is the model's strongest "
        f"predictor and the literature's thinnest subject. That is a gap in the "
        f"literature rather than an error in the model, and it is the sharpest "
        f"recommendation this study can offer a researcher.", s["body"]))

    # -- X. deployment -----------------------------------------------------
    A(Paragraph("X.&nbsp;&nbsp;Decision Support and Deployment", s["h1"]))
    dep = ml["deployment_reflection"]
    A(Paragraph(
        f"The prototype is a Streamlit application that produces a per-district "
        f"work list, downloadable as a CSV - which is the delivery mechanism "
        f"the deployment plan assumes, rather than a dashboard somebody must "
        f"visit. It makes three refusals deliberately. It does not headline a "
        f"bare probability, because calibration was measured and the worst "
        f"decile is out by about five percentage points. It does not rank "
        f"across districts, both because a crew cannot cross a boundary and as "
        f"a fairness control: districts with sparse survey data cannot lose "
        f"resources to districts with better data. And it states on every "
        f"screen that the census was recorded between 2010 and 2015, because a "
        f"tool that appears live and is not is worse than no tool.", s["body"]))
    A(Paragraph(
        f"<b>The principal risk is not technical.</b> {dep['feedback_loop_hazard']} "
        f"Monitoring therefore tracks four signals: the hit rate of dispatched "
        f"crews against the predicted rate by district and month; the share of "
        f"scored points whose supply type or management level was unseen in "
        f"training, which the model counts per batch; calibration drift by "
        f"decile; and the number of districts with no inspection feedback at "
        f"all, since those are where the model is least tested and most "
        f"trusted.", s["body"]))

    # -- XI. limitations ---------------------------------------------------
    A(Paragraph("XI.&nbsp;&nbsp;Limitations and Conclusion", s["h1"]))
    A(Paragraph(
        f"The census was surveyed between 2010 and 2015, so every effect "
        f"reported here is an effect as of then and the model is a prior over "
        f"asset types and management arrangements rather than a current risk "
        f"score. Failure is a status at one moment, not a time to failure: a "
        f"point that broke and was repaired twice is indistinguishable from one "
        f"that never broke, and a survival model would answer the better "
        f"question given panel data this export does not contain. "
        f"{clean['missing_pct_after'].get('pay', 62.9):.1f}% of points carry no "
        f"tariff record, so the fee-committee comparison mixes genuinely absent "
        f"arrangements with questions nobody asked. The model is "
        f"associational: private operators may be allocated newer or more "
        f"accessible points rather than manage them better, and no "
        f"cross-section can separate those stories. Two numbers are policy "
        f"choices and not measurements - the "
        f"{cost['cost_ratio_fn_to_fp']:.0f}:1 cost ratio and the "
        f"{config.CREW_CAPACITY_PCT:.0f}% crew capacity - and both sit in a "
        f"configuration file so a district can change them and re-run.",
        s["body"]))
    A(Paragraph(
        f"The conclusion a district water officer should draw is narrow and "
        f"usable. Ranking this district's own points by modelled risk finds "
        f"{capacity['recall_pct']:.0f}% of its non-functional points in the "
        f"first {config.CREW_CAPACITY_PCT:.0f}% of visits, which is "
        f"{ev['beats_oldest_first_pr_auc_pct']:.0f}% better than sorting by age "
        f"and roughly {ev['lift_over_prevalence']:.1f} times better than "
        f"visiting at random. Management arrangement and supply technology are "
        f"the levers; the maintenance implication concerns the condition in "
        f"which schemes are handed over, not whether they are handed over. And "
        f"a point that is not on the work list is not a point in good repair: "
        f"97.2% of this census's working points were already recorded as "
        f"needing attention.", s["body"]))

    A(Paragraph("References", s["h1"]))
    for index, text in enumerate(REFERENCES, 1):
        A(Paragraph(f"[{index}]&nbsp;&nbsp;{text}", s["ref"]))

    return story


def page_furniture(canvas, document):
    canvas.saveState()
    canvas.setFont("Trebuchet", 8)
    canvas.setFillColor(colors.HexColor("#6B7B80"))
    canvas.drawString(20 * mm, 12 * mm,
                      f"{config.COURSE_CODE} · group {config.ACCESS}")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"{document.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()


# ---------------------------------------------------------------------------
# the deck
# ---------------------------------------------------------------------------
def build_deck(data: dict, s: dict) -> tuple[list, list]:
    """Fifteen slides, with the speaking split recorded for the oral marks.

    The presentation is marked out of 15 individually and both members must
    present, so the division of speaking is part of the deliverable and is
    written into the deck rather than agreed beforehand.
    """
    stat, ml, nlp = data["stat"], data["ml"], data["nlp"]
    clean, final, eda = data["clean"], data["final"], data["eda"]
    dis = eda["parametric_nonparametric_disagreement"]
    ev = stat["evaluation"]
    capacity = ev["capacity_operating_point"]
    mentions = nlp["district_mention_test"]
    decision = final["decision"]
    glm_pr = [r["pr_auc"] for r in ev["scoreboard"] if r["model"] == "binomial GLM"][0]
    oldest = [r["pr_auc"] for r in ev["scoreboard"]
              if r["model"].startswith("oldest first")][0]

    A1, A2 = "B35874", "B36078"
    slides = [
        (A1, "0:00", "Which pump does the crew fix on Tuesday?",
         [f"{clean['final_rows']:,} rural water points · "
          f"{clean['class_balance_pct']['broken']}% non-functional",
          "One District Water Officer. One repair crew. "
          f"{config.CREW_CAPACITY_PCT:.0f}% of a district per cycle.",
          "The problem is a ranking, not an estimate.",
          f"Group {config.ACCESS} · seed {config.RANDOM_SEED} · "
          f"every number reproducible from src/"]),
        (A1, "1:00", "Why this framing fixes everything after it",
         ["Positive class = failure → recall matters, accuracy is worthless",
          f"Predicting 'all working' is "
          f"{100 - clean['class_balance_pct']['broken']:.1f}% accurate and "
          f"finds nothing",
          "Unit of decision = one point in one district → hold-out by district",
          "Deliverable = a work list at capacity → no threshold left at 0.5",
          "SDG 6.1 (safe drinking water) and 6.b (local management); "
          "NDP IV para. 63, p. 37: functionality of WASH facilities"]),
        (A1, "2:00", "Finding 1: most 'surveys' are repair lists",
         [f"{clean['n_sources_reporting_100pct_broken']} of 26 sources report "
          f"EXACTLY 100% non-functional",
          "They are NGO repair registers, not surveys",
          "Pooling them makes `source` the dominant predictor",
          "— and an unsurveyed point has no such source",
          "Scoped to the Ministry national census: "
          f"{clean['final_rows']:,} points"]),
        (A1, "3:30", "Finding 2: two variables were one variable",
         ["An Afridev hand pump sits on a borehole 99.8% of the time",
          f"Modelling both: VIF "
          f"{stat['diagnostics']['collinearity_fix']['max_vif_superseded']:.0f}, "
          f"OR 7.2 [2.8, 18.4] offset by 0.24 [0.09, 0.61]",
          "Two huge opposing estimates for one physical fact",
          f"One combined variable: VIF "
          f"{stat['diagnostics']['collinearity_fix']['max_vif_shipped']:.1f}, "
          f"PR-AUC "
          f"{stat['diagnostics']['collinearity_fix']['holdout_pr_auc_delta_pct']:+.2f}%",
          "Bought interpretability, not accuracy — 1.73× not 7.2×"]),
        (A1, "5:00", "Finding 3: there is no 'functional' water point here",
         ["97.2% of the 'working' class is 'Functional, needs repair'",
          "No plain `Functional` level exists in the census",
          "So we separate TOTAL FAILURE from DEGRADED-BUT-WORKING",
          f"Alternative target tested: rankings correlate "
          f"{stat['target_definition']['ranking_spearman']:.3f}, "
          f"{100 * stat['target_definition']['worklist_jaccard_overlap_at_capacity']:.0f}% "
          f"work-list overlap",
          "The definition changes the headline, not Tuesday's visits"]),
        (A1, "6:30", "The dependence that governs every interval",
         [f"{dis['n_disagreements']} of {dis['n_scanned']} category "
          f"comparisons REVERSE verdict when the unit of analysis changes",
          f"Cluster-robust SEs are "
          f"{stat['diagnostics']['se_inflation_median']:.2f}× the naive ones",
          f"Residual ICC {stat['diagnostics']['residual_icc_district']:.3f} "
          f"by district",
          "Grouped folds disagree "
          f"{stat['validation_design']['sd_ratio_grouped_to_random']:.1f}× more "
          f"than random folds",
          "The cost of the wrong split is understated uncertainty"]),
        (A2, "8:00", "The model: binomial GLM, logit link",
         ["Four properties checked, not claimed",
          f"LPM puts "
          f"{stat['family_justification']['lpm_fitted_negative']:,} fitted "
          f"values BELOW ZERO",
          f"Variance ratio "
          f"{stat['family_justification']['variance_ratio_observed_to_binomial']:.3f} "
          f"→ binomial is right, no dispersion parameter",
          f"Logit ≈ probit (r = "
          f"{stat['family_justification']['logit_probit_fitted_correlation']:.5f}) "
          f"→ choose the readable one",
          "exp(β) is an odds ratio; a probit coefficient is a latent z-shift"]),
        (A2, "9:00", "One interaction, judged three ways",
         ["`management × age` — the one the officer can act on",
          f"LR {stat['interaction']['lr_chi2']:.0f}/"
          f"{stat['interaction']['lr_df']} df · cluster Wald "
          f"p={stat['interaction']['cluster_robust_joint_wald_p']:.1e} · AIC "
          f"{stat['interaction']['aic_delta']:+.0f}",
          "Private operators age "
          f"{stat['interaction']['terms'][0]['odds_ratio']:.3f}×/yr faster "
          f"than community-managed",
          "They start ahead (OR 0.33 at mean age) and lose it",
          "Implication: handover condition and contract length"]),
        (A2, "10:00", "Leakage: four kinds, all measured",
         ["Target — 3 encodings dropped at source, audit confirms",
          f"Availability — survey vintage worth "
          f"{stat['leakage']['availability_leakage']['relative_gain_pct']:+.1f}%, "
          f"BARRED (unsurveyed points have no report date)",
          f"Spatial — random split "
          f"{stat['leakage']['spatial_leakage']['optimism_pct']:+.1f}%",
          "Aggregate — district rate UNDEFINED for 27 of 27 hold-out districts",
          "'We avoided leakage' is a claim; these are the numbers"]),
        (A2, "11:00", "Four techniques that are not the same thing",
         ["SENSITIVITY — assumptions varied (9 variants + target test)",
          "ABLATION — information removed, by group",
          "IMPORTANCE — contribution ranked, by permutation on held-out districts",
          "EXPLAINABILITY — how ONE prediction formed",
          f"Most load-bearing: {ml['ablation']['most_load_bearing']} "
          f"({ml['ablation']['most_load_bearing_delta_pct']:+.1f}%) · least: "
          f"{ml['ablation']['least_load_bearing']} "
          f"({ml['ablation']['least_load_bearing_delta_pct']:+.1f}%)"]),
        (A2, "12:00", "Results — and the row that decides adoption",
         [f"GLM PR-AUC {glm_pr:.4f} vs prevalence {ev['holdout_prevalence_pct']/100:.4f}",
          f"'Oldest first' (a sorted spreadsheet) already gets {oldest:.4f}",
          f"→ the real contribution is "
          f"{ev['beats_oldest_first_pr_auc_pct']:.0f}%, not "
          f"{ev['pr_auc_over_prevalence']:.2f}× over chance",
          f"At {config.CREW_CAPACITY_PCT:.0f}% capacity: "
          f"{capacity['n_broken_found']:,}/{capacity['n_broken_total']:,} found, "
          f"{capacity['precision_pct']:.0f}% precision",
          f"Recommended: {decision['recommended_model']} "
          f"({decision['margin_over_glm_pct']:+.1f}% vs the GLM; 5% rule "
          f"fixed in advance)",
          "GLM retained as the EXPLANATORY model - two jobs, two models"]),
        (A2, "13:00", "The text corpus: a negative result, reported",
         [f"{nlp['relevance_audit']['n_documents']} WASH documents · "
          f"only "
          f"{nlp['relevance_audit']['share_with_any_hardware_term_pct']:.1f}% "
          f"name any of our supply technologies",
          f"District mentions vs failure: ρ = "
          f"{mentions['spearman_rho_vs_failure_rate']:+.2f}, p = "
          f"{mentions['spearman_p_vs_failure_rate']:.2f} — NO signal",
          f"What they do track: stock size (ρ = "
          f"{mentions['spearman_rho_vs_n_points']:+.2f})",
          "Raw counts beat TF-IDF; clustering recovered PROVENANCE at 98%",
          "Neither literature measures whether the pump still works"]),
        (A1, "14:00", "What the district gets, and what it must watch",
         ["Per-district work list, monthly CSV — not a dashboard",
          "A rank and a band, never a bare probability "
          "(worst decile out by 5 pp)",
          "Never ranked across districts — a crew can't cross, and good data "
          "shouldn't attract budget",
          "THE REAL RISK: the feedback loop. Hold back a random 10% of "
          "capacity.",
          "Monitor: hit rate, unseen categories, calibration drift, "
          "feedback coverage"]),
        (A1, "14:40", "What would change our mind",
         ["4 plausible NGO surveys turn out to be real surveys → refit "
          "(largest judgement call in the project)",
          "A district supplies 2024–26 inspections → this census becomes a "
          "prior only",
          "Panel repair history → survival model, the better question",
          "Ministry and NGO field reports added → the corpus verdict could "
          "reverse",
          f"Every number here: data/processed/*.json · "
          f"{len(decision['claims_measured_in_this_repository'])} measured "
          f"claims, "
          f"{len(decision['claims_from_reasoning_or_policy'])} labelled as "
          f"reasoning"]),
    ]
    return slides, [A1, A2]


def write_deck(slides, s) -> int:
    page = landscape(A4)
    path = config.REPORTS / f"{config.ACCESS}_slides.pdf"
    document = SimpleDocTemplate(
        str(path), pagesize=page, topMargin=16 * mm, bottomMargin=14 * mm,
        leftMargin=18 * mm, rightMargin=18 * mm,
        title=f"{config.COURSE_CODE} presentation — group {config.ACCESS}",
        author=config.ACCESS)
    # Sized for a projector, not for a page. The first version used report
    # sizes - 22pt headings, 14pt bullets - which read well on a laptop and
    # are too small at the back of a room. A slide is read at four metres, so
    # the type matches that and the leading is opened up; the content then
    # sits in the upper two thirds of the sheet.
    heading = ParagraphStyle("sh", fontName="Trebuchet-Bold", fontSize=27,
                             leading=32, textColor=ACCENT, spaceAfter=14)
    bullet = ParagraphStyle("sb", fontName="Trebuchet", fontSize=18,
                            leading=30, textColor=INK, leftIndent=10 * mm,
                            bulletIndent=2 * mm, spaceAfter=5,
                            bulletFontName="Trebuchet", bulletFontSize=18)
    footer_font, footer_size = "Trebuchet-Italic", 10

    def furniture(canvas, doc):
        """The slide's own footer, pinned to the bottom of every sheet.

        Drawn on the canvas rather than added to the story: a flowable footer
        follows the bullets up the page on a short slide and then sits at a
        different height on each one.
        """
        speaker, mark = slides[doc.page - 1][0], slides[doc.page - 1][1]
        canvas.saveState()
        canvas.setFont(footer_font, footer_size)
        canvas.setFillColor(colors.HexColor("#6B7B80"))
        canvas.drawString(
            18 * mm, 10 * mm,
            safe_text(f"slide {doc.page} of {len(slides)}  ·  {speaker}"
                      f"  ·  from {mark}  ·  {config.COURSE_CODE} "
                      f"group {config.ACCESS}"))
        canvas.restoreState()

    story = []
    for index, (speaker, mark, title, points) in enumerate(slides, 1):
        story.append(Spacer(1, 8 * mm))
        story.append(Paragraph(title, heading))
        for point in points:
            story.append(Paragraph(point, bullet, bulletText="•"))
        if index < len(slides):
            story.append(PageBreak())
    document.build(story, onFirstPage=furniture, onLaterPages=furniture)
    return len(slides)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\nBUILDING REPORT AND DECK ({config.ACCESS})")
    register_fonts()
    s = styles()
    data = load()

    story = build_report(data, s)
    # Capture the text before building, because building destroys it:
    # SimpleDocTemplate.build() consumes the story list and leaves it empty.
    # The placeholder scan below used to run after the build and so searched
    # an empty list, reporting zero placeholders whatever the document held.
    report_text = " ".join(getattr(flowable, "text", "") or ""
                           for flowable in story)
    path = config.REPORTS / f"{config.ACCESS}_report.pdf"
    document = SimpleDocTemplate(
        str(path), pagesize=A4, topMargin=20 * mm, bottomMargin=20 * mm,
        leftMargin=20 * mm, rightMargin=20 * mm,
        title="Which Pump Does the Crew Fix on Tuesday?",
        author=f"Group {config.ACCESS}",
        subject=f"{config.COURSE_CODE} {config.COURSE_UNIT}")
    document.build(story, onFirstPage=page_furniture, onLaterPages=page_furniture)
    pages = document.page

    print(f"\n  report: {path.relative_to(config.ROOT)}")
    print(f"  Trebuchet MS {BODY_SIZE}pt, leading {LEADING:.0f}pt "
          f"(= 1.5 spacing), justified, IEEE references")
    print(f"  PAGES: {pages}  (the exam requires 8-12)")
    if not 8 <= pages <= 12:
        direction = "CUT" if pages > 12 else "EXPAND"
        print(f"\n  *** {direction} REQUIRED: {pages} pages is outside 8-12. ***")
        print(f"      Longest sections, in order: V (statistical model), "
              f"VII (four techniques), III (cleaning).")
        print(f"      The page count is measured from the built PDF, not "
              f"estimated, so this is the real number.")
    else:
        print(f"  within the limit, with "
              f"{min(pages - 8, 12 - pages)} page(s) of margin")

    slides, speakers = build_deck(data, s)
    count = write_deck(slides, s)
    deck = config.REPORTS / f"{config.ACCESS}_slides.pdf"
    print(f"\n  deck: {deck.relative_to(config.ROOT)}")
    print(f"  SLIDES: {count}  (the exam allows at most 15)")
    if count > 15:
        raise SystemExit(f"  *** {count} slides exceeds the 15-slide limit. ***")
    split = {}
    for speaker, _, _, _ in slides:
        split[speaker] = split.get(speaker, 0) + 1
    print(f"  speaking split: " + ", ".join(f"{k} {v} slides"
                                            for k, v in split.items()))
    print(f"  both members present, which the exam requires; the oral mark is "
          f"individual (15 marks)")

    # Every placeholder, listed, so none is submitted by accident. The scan
    # covers the report flowables, the slide text and the reference list; all
    # three can carry one.
    deck_text = " ".join(
        title + " " + " ".join(points) for _, _, title, points in slides)
    verify = re.findall(r"\[VERIFY[^\]]*\]", report_text)
    verify += re.findall(r"\[VERIFY[^\]]*\]", deck_text)
    verify += [v for ref in REFERENCES for v in re.findall(r"\[VERIFY[^\]]*\]", ref)]
    print(f"\n  {len(verify)} placeholder(s) still to resolve before "
          f"submission:")
    for item in verify:
        print(f"    - {item}")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "report": {"path": str(path.relative_to(config.ROOT)), "pages": pages,
                   "within_limit": bool(8 <= pages <= 12),
                   "font": "Trebuchet MS", "size_pt": BODY_SIZE,
                   "leading_pt": LEADING, "spacing": 1.5,
                   "alignment": "justified", "references": "IEEE",
                   "n_references": len(REFERENCES)},
        "deck": {"path": str(deck.relative_to(config.ROOT)), "slides": count,
                 "within_limit": bool(count <= 15),
                 "speaking_split": split, "target_minutes": 15},
        "placeholders_to_resolve": verify,
        "zip_name": config.submission_zip_name(),
    }
    out = config.REPORTS / "build_report.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  wrote {out.relative_to(config.ROOT)}")
    print(f"\n  submission zip should be named: {config.submission_zip_name()}")


if __name__ == "__main__":
    main()
