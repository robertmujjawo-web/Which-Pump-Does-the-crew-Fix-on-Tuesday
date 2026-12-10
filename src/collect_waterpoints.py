"""Milestone 1: collect the Uganda water point panel from WPdx+, reproducibly.

    python src/collect_waterpoints.py

Four things this needs beyond running once:

* The resource id is resolved, not trusted. jfkt-jmqv returned {"error":
  true, "code": "dataset.missing"}, because Socrata ids change when a
  publisher re-publishes. The script asks the catalogue API which datasets
  the domain serves and matches on title, falling back to the configured id
  only if the catalogue is unreachable.
* Paging is ordered. See net.Session.socrata_pages: without $order the same
  query returns a different file every run.
* The exam's thresholds are asserted. 4,000 observations and 8 variables are
  checked in code, so a truncated download fails loudly.
* Provenance is recorded. Endpoint, query, UTC timestamp, row and column
  counts, licence and a SHA-256 of the written file go into provenance.json.

Licence: WPdx data is published under CC BY 4.0. Attribution is required and
is recorded in provenance.json and the README.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import pandas as pd

import config
from net import CollectionError, Session

WPDX_TITLE = "Water Point Data Exchange - Plus (WPdx+)"
LICENCE = "CC BY 4.0 (Water Point Data Exchange)"

# WPdx+ ships 45 columns, three of which are copies of the target. The ones
# kept here are the outcome, plausible drivers of failure, or needed to define
# the dependence structure.
KEEP = [
    # identity and bookkeeping (dropped before modelling, needed for cleaning)
    "wpdx_id", "row_id", "source", "dataset_title", "report_date",
    "is_latest", "is_duplicate", "location_id",
    # the outcome, in all three of its encodings, so cleaning can prove they
    # agree before two of them are dropped
    "status_id", "status_clean", "status",
    # geography and the dependence unit
    "clean_adm1", "clean_adm2", "clean_adm3", "lat_deg", "lon_deg", "is_urban",
    # the asset itself
    "water_source_clean", "water_tech_clean", "facility_type", "install_year",
    "management_clean", "pay", "subjective_quality",
    # accessibility and demand
    "distance_to_city", "distance_to_town", "distance_to_primary",
    "distance_to_tertiary", "cluster_size", "usage_capacity",
    "water_point_population", "local_population_1km", "crucial_importance",
    "pressure_score", "assigned_population",
]


def resolve_resource(session: Session) -> str:
    """Ask the catalogue which id currently serves WPdx+.

    Falls back to the configured id if the catalogue is unreachable, and says
    so rather than pretending the lookup happened.
    """
    print("  resolving the WPdx+ resource id through the Socrata catalogue")
    try:
        payload = session.get_json(
            config.SOCRATA_CATALOG_API,
            {"domains": config.SOCRATA_DOMAIN, "limit": 100},
        )
    except CollectionError as exc:
        print(f"    catalogue unreachable ({exc}); falling back to the id "
              f"recorded in config: {config.WPDX_PLUS_RESOURCE}")
        return config.WPDX_PLUS_RESOURCE

    found: dict[str, str] = {}
    for entry in payload.get("results", []):
        resource = entry.get("resource", {})
        name, rid = resource.get("name", ""), resource.get("id", "")
        if name and rid:
            found[name] = rid
    if WPDX_TITLE in found:
        rid = found[WPDX_TITLE]
        print(f"    matched {WPDX_TITLE!r} -> {rid}")
        if rid != config.WPDX_PLUS_RESOURCE:
            print(f"    NOTE: this differs from config "
                  f"({config.WPDX_PLUS_RESOURCE}). The live id wins; update "
                  f"config.WPDX_PLUS_RESOURCE so the change is recorded.")
        return rid

    print(f"    {WPDX_TITLE!r} not in the catalogue listing; falling back to "
          f"{config.WPDX_PLUS_RESOURCE}")
    return config.WPDX_PLUS_RESOURCE


def count_rows(session: Session, resource: str, where: str) -> int:
    url = f"https://{config.SOCRATA_DOMAIN}/resource/{resource}.json"
    payload = session.get_json(url, {"$select": "count(*)", "$where": where})
    return int(payload[0]["count_1"])


def download(session: Session, resource: str) -> pd.DataFrame:
    url = f"https://{config.SOCRATA_DOMAIN}/resource/{resource}.json"
    where = f"country_name = '{config.COUNTRY}'"

    expected = count_rows(session, resource, where)
    print(f"  server reports {expected:,} {config.COUNTRY} records")

    frames: list[pd.DataFrame] = []
    collected = 0
    for page_number, page in enumerate(
            session.socrata_pages(url, where=where, order="row_id",
                                  page_size=config.SOCRATA_PAGE_SIZE), start=1):
        frames.append(pd.DataFrame(page))
        collected += len(page)
        print(f"    page {page_number:>3}  {len(page):>6,} rows  "
              f"{collected:>7,} / {expected:,}")
    if not frames:
        raise CollectionError(
            f"no records returned for {config.COUNTRY}. The filter column may "
            f"have been renamed; check the live schema before changing it.")

    frame = pd.concat(frames, ignore_index=True)

    # Ordered paging should give exactly the counted rows. A mismatch means
    # the dataset changed mid-download, leaving a mixture of two versions.
    if len(frame) != expected:
        print(f"  WARNING: collected {len(frame):,} but the count said "
              f"{expected:,}. The dataset was probably republished during the "
              f"download. Re-run before analysing; do not patch the file.")

    # row_id is the paging key, so duplicates here mean the ordering failed.
    duplicate_keys = int(frame["row_id"].duplicated().sum())
    if duplicate_keys:
        raise CollectionError(
            f"{duplicate_keys:,} duplicated row_id values: the paged read was "
            f"not deterministic. This is the failure $order exists to prevent.")

    available = [c for c in KEEP if c in frame.columns]
    missing = [c for c in KEEP if c not in frame.columns]
    if missing:
        print(f"  NOTE: {len(missing)} requested columns are absent from the "
              f"live schema and are skipped: {', '.join(missing)}")
    return frame[available]


def assert_exam_thresholds(frame: pd.DataFrame) -> None:
    rows, cols = frame.shape
    print(f"\n  volume check: {rows:,} observations x {cols} variables")
    if rows < config.MIN_OBSERVATIONS:
        raise SystemExit(
            f"FAIL: {rows:,} observations is below the exam's minimum of "
            f"{config.MIN_OBSERVATIONS:,}.")
    if cols < config.MIN_VARIABLES:
        raise SystemExit(
            f"FAIL: {cols} variables is below the exam's minimum of "
            f"{config.MIN_VARIABLES}.")
    print(f"  PASS: both exam minima met "
          f"({config.MIN_OBSERVATIONS:,} observations, "
          f"{config.MIN_VARIABLES} variables)")


def describe(frame: pd.DataFrame) -> dict:
    """A first look, printed at collection time so surprises surface early."""
    out: dict[str, object] = {}
    status = frame["status_id"].value_counts(dropna=False).to_dict()
    out["status_id_counts"] = {str(k): int(v) for k, v in status.items()}
    known = frame[frame["status_id"].isin(
        [config.STATUS_FUNCTIONAL, config.STATUS_BROKEN])]
    if len(known):
        broken = (known["status_id"] == config.STATUS_BROKEN).mean()
        out["broken_share_of_known_pct"] = round(float(broken * 100), 2)
    print("\n  outcome as collected:")
    for key, value in out["status_id_counts"].items():
        print(f"    status_id = {key:<10} {value:>7,}")
    if "broken_share_of_known_pct" in out:
        print(f"    non-functional share of known: "
              f"{out['broken_share_of_known_pct']:.2f}%  "
              f"<- the positive class, and it is the minority")

    for col in (config.REGION_COL, config.DISTRICT_COL, config.SUBCOUNTY_COL):
        if col in frame:
            out[f"n_{col}"] = int(frame[col].nunique())
    print(f"\n  geography: {out.get('n_' + config.REGION_COL, 0)} regions, "
          f"{out.get('n_' + config.DISTRICT_COL, 0)} districts, "
          f"{out.get('n_' + config.SUBCOUNTY_COL, 0)} sub-counties")

    if "install_year" in frame:
        year = pd.to_numeric(frame["install_year"], errors="coerce")
        impossible = year[year > config.INSTALL_YEAR_MAX].dropna()
        out["install_year_missing"] = int(year.isna().sum())
        out["install_year_impossible"] = int(len(impossible))
        out["install_year_impossible_values"] = sorted(
            {int(v) for v in impossible.unique()})
        print(f"\n  install_year: {out['install_year_missing']:,} missing, "
              f"{out['install_year_impossible']:,} impossible "
              f"{out['install_year_impossible_values']}")
        print("    These are data-entry errors, not installation dates. They "
              "are flagged in cleaning, not silently clipped.")

    if {"is_latest", "is_duplicate"} <= set(frame.columns):
        dup = frame[frame["is_duplicate"].astype(str).str.lower() == "true"]
        out["flagged_duplicates"] = int(len(dup))
        print(f"\n  rows the publisher flags as duplicates: "
              f"{out['flagged_duplicates']:,}")

    out["sources"] = int(frame["source"].nunique()) if "source" in frame else 0
    print(f"  distinct survey sources: {out['sources']} "
          f"- a dependence unit as real as geography")
    return out


def main() -> None:
    print("=" * 74)
    print(f"Collecting the {config.COUNTRY} water point panel (WPdx+)")
    print("=" * 74)

    session = Session()
    resource = resolve_resource(session)
    frame = download(session, resource)
    assert_exam_thresholds(frame)
    summary = describe(frame)

    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.RAW_CSV, index=False)
    digest = hashlib.sha256(config.RAW_CSV.read_bytes()).hexdigest()
    print(f"\n  wrote {config.RAW_CSV.relative_to(config.ROOT)}  "
          f"({config.RAW_CSV.stat().st_size / 1_048_576:.1f} MiB)")
    print(f"  sha256 {digest}")

    record = {
        "dataset": "Water Point Data Exchange Plus (WPdx+)",
        "publisher": "Water Point Data Exchange",
        "country_filter": config.COUNTRY,
        "endpoint": f"https://{config.SOCRATA_DOMAIN}/resource/{resource}.json",
        "resource_id_used": resource,
        "resource_id_in_config": config.WPDX_PLUS_RESOURCE,
        "catalogue_api": config.SOCRATA_CATALOG_API,
        "licence": LICENCE,
        "attribution": ("Water Point Data Exchange (WPdx+), accessed via the "
                        "Socrata Open Data API. Licensed CC BY 4.0."),
        "api_key_required": False,
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "column_names": list(frame.columns),
        "sha256": digest,
        "exam_minima": {"observations": config.MIN_OBSERVATIONS,
                        "variables": config.MIN_VARIABLES},
        "first_look": summary,
    }
    existing = {}
    if config.PROVENANCE_JSON.exists():
        existing = json.loads(config.PROVENANCE_JSON.read_text(encoding="utf-8"))
    existing["waterpoints"] = record
    config.PROVENANCE_JSON.write_text(
        json.dumps(existing, indent=2), encoding="utf-8")
    print(f"  recorded provenance in "
          f"{config.PROVENANCE_JSON.relative_to(config.ROOT)}")
    print("\nNext: python src/collect_text.py")


if __name__ == "__main__":
    try:
        main()
    except CollectionError as exc:
        print(f"\nCOLLECTION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
