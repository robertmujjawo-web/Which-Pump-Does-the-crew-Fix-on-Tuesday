"""Paths, identifiers, thresholds and the random seed.


"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
ACCESS = "B35874_B36078"          
PROGRAMME = "MSDS1"
COURSE_UNIT = "Data Science Lifecycle"
COURSE_CODE = "DSC8203"
SEMESTER = "Advent 2026"
INSTITUTION = "Uganda Christian University"

def submission_zip_name() -> str:
    """The zip name the exam paper specifies, built rather than typed."""
    return f"{ACCESS}_{PROGRAMME}_{COURSE_UNIT}.zip"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Used by every split, resampling and model constructor.
RANDOM_SEED = 7

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
NOTEBOOKS = ROOT / "notebooks"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS, NOTEBOOKS, REPORTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_RAW / f"{ACCESS}_raw.csv"
TEXT_CSV = DATA_RAW / f"{ACCESS}_text.csv"
CLEAN_CSV = DATA_PROCESSED / f"{ACCESS}_clean.csv"
PROVENANCE_JSON = DATA_RAW / "provenance.json"

STAT_MODEL_PKL = MODELS / f"{ACCESS}_Stat_model.pkl"
ML_MODEL_PKL = MODELS / f"{ACCESS}_ML_model.pkl"
RECOMMENDED_MODEL_PKL = MODELS / f"{ACCESS}_recommended_model.pkl"

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
# WPdx+ is the enriched Water Point Data Exchange release: one row per water
# point observation, with administrative, technology, management and
# accessibility attributes harmonised across source surveys.
#
# Dataset ids change. jfkt-jmqv returned {"code": "dataset.missing"}, so the
# collector resolves ids through the Socrata catalogue API instead.
SOCRATA_DOMAIN = "data.waterpointdata.org"
SOCRATA_CATALOG_API = "https://api.us.socrata.com/api/catalog/v1"
WPDX_PLUS_RESOURCE = "eqje-vguj"          # Water Point Data Exchange - Plus
WPDX_BASIC_RESOURCE = "jfkt-jmqa"         # WPdx-Basic, used only as a fallback
SOCRATA_PAGE_SIZE = 5_000                 # well inside the anonymous limit

COUNTRY = "Uganda"

WORLDBANK_WDS_API = "https://search.worldbank.org/api/v3/wds"
EUROPEPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

# No API key is required by any of the three endpoints, so none exists in this
# repository and none is needed to reproduce the project.
USER_AGENT = "dsc8203-coursework/1.0 (university coursework; python-requests)"

# ---------------------------------------------------------------------------
# Exam thresholds, asserted in code rather than trusted
# ---------------------------------------------------------------------------
MIN_OBSERVATIONS = 4_000
MIN_VARIABLES = 8
MIN_TEXT_DOCS = 300
MIN_TEXT_CHARS = 200          # below this an abstract is a stub, not a document

# ---------------------------------------------------------------------------
# Domain rules
# ---------------------------------------------------------------------------
# status_id is the WPdx functionality flag: Yes, No or Unknown. The target is
# the failure event, so the positive class is the one a crew is dispatched to
# and recall is measured on it.
TARGET = "is_broken"
POSITIVE_CLASS_MEANING = "water point is non-functional"

# Unknown is dropped, not imputed: either label would manufacture an outcome.
# The count goes in the cleaning log.

# A second definition of failure, kept so the choice can be tested.
# "Functional, not in use" is a failure to a community but not to an engineer.
# train_stat.py refits on both and compares the resulting work lists.
ALTERNATIVE_TARGET = "is_broken_or_unused"

# Both outcome columns. Feature selection must exclude all of them, not only
# the one being modelled.
TARGET_COLUMNS = (TARGET, ALTERNATIVE_TARGET)

STATUS_FUNCTIONAL = "Yes"
STATUS_BROKEN = "No"
STATUS_UNKNOWN = "Unknown"

# Validity bounds. The raw data holds install years of 2040, 2043, 2045 and
# 2050, plus some implausibly early ones. Both ends are flagged, not clipped.
INSTALL_YEAR_MIN = 1900
INSTALL_YEAR_MAX = 2026       # the collection year; later is impossible

# WPdx administrative hierarchy: adm1 region, adm2 district, adm3 sub-county.
# Clustering is at sub-county level, where crews, water user committees and
# survey campaigns operate.
REGION_COL = "clean_adm1"
DISTRICT_COL = "clean_adm2"
SUBCOUNTY_COL = "clean_adm3"
CLUSTER_COL = SUBCOUNTY_COL

# ---------------------------------------------------------------------------
# The stakeholder's actual constraint
# ---------------------------------------------------------------------------
# The share of a district's water points one crew can visit in a planning
# cycle. Thresholds are justified against this rather than left at 0.5.
CREW_CAPACITY_PCT = 10.0

# Cost ratio for the cost-sensitive threshold. A missed failure leaves a
# community without water until the next survey; a wasted visit costs fuel and
# a crew-day.
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0

# ---------------------------------------------------------------------------
# Validation design
# ---------------------------------------------------------------------------
# The hold-out is spatial: whole districts are held out, so the score measures
# transfer to an unsurveyed district. Neighbouring points share survey
# campaign, technology vintage and water table, so a random split flatters.
HOLDOUT_DISTRICT_PCT = 20.0
CV_FOLDS = 5

# Columns that must never reach a model. All three are encodings of the target
# or derived from the report that recorded it.
LEAKY_COLUMNS = (
    "status",              # 0/1 numeric copy of the target
    "status_clean",        # free-text copy of the target
    "status_id",           # the target itself
    "water_point_history", # JSON blob containing past status_id values
    "staleness_score",     # derived from report recency, not from the asset
    "days_since_report",   # same
    "is_latest",           # a bookkeeping flag of the export, not an attribute
    "is_duplicate",
    "row_id",
    "count",
)
LEAKAGE_CORR_THRESHOLD = 0.95

# Availability leakage. These columns are not encodings of the outcome, but
# they are unknown for the rows the officer has to act on: an unsurveyed point
# has no report date. A model leaning on survey vintage cross-validates well
# and says nothing about the points it is meant to triage.
#
# Allowed in the explanatory model, barred from the predictive one.
# train_stat.py fits both and reports the gap.
AVAILABILITY_ONLY_COLUMNS = ("report_date", "report_year")

# age_years is available at prediction time but is not a model input: within
# the census it is a deterministic function of age_at_report and report_year,
# so it would reintroduce survey vintage. Models are fitted on age_at_report
# and scored with age as of today. See clean.py.
MODEL_AGE_COLUMN = "age_at_report"
DEPLOYMENT_AGE_COLUMN = "age_years"
