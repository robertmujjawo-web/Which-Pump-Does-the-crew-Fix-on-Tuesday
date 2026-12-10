"""Milestone 1: clean the water point panel.

    python src/clean.py

Nine ordered stages. Two orderings matter:

* Scoping first. Diagnostics computed before the sampling frame is fixed
  describe a mixture of a national census and eleven NGO repair lists;
  outlier checks, failure rates and missingness all shift once it is correct.
* Deduplication before the target is defined, or a point appearing twice with
  two recorded statuses contributes twice to the class balance.

Impossible install years and publisher-flagged duplicates are flagged in
columns rather than dropped, so the sensitivity analysis can refit without
them.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config

# The census. Eleven other sources report exactly 100% non-functional because
# they are repair target lists rather than surveys; see PLAN.md section 3.1.
CENSUS_SOURCE = "Ministry of Water and Environment, Uganda"

# Sources that look like genuine surveys (failure rates 18-36%) but are small
# and geographically narrow. Excluded from the main frame; the sensitivity
# analysis refits with them.
PLAUSIBLE_SURVEYS = (
    "The Water Trust", "Water For People", "Water for People", "IRC",
    "YouthMappers Gulu Chapter", "CARE-Uganda-Otuke",
)

BROKEN_LEVELS = {
    "Non-Functional",
    "Non-Functional, dry season",
    "Abandoned/Decommissioned",
}
FUNCTIONAL_LEVELS = {
    "Functional",
    "Functional, needs repair",
    "Functional, not in use",
}

# Uganda's bounding box, generous by a degree on each side so that a genuine
# border point is not discarded as an error.
LAT_MIN, LAT_MAX = -2.0, 5.0
LON_MIN, LON_MAX = 28.5, 36.0

# clean_adm1 already carries each district's region. The failed-merge check
# rebuilds the district -> region map and asserts it is a function; a district
# under two regions would duplicate rows in any later merge.
UNKNOWN = "Unknown"
CATEGORICAL_WITH_UNKNOWN = (
    "water_source_clean", "water_tech_clean", "management_clean",
)

log: list[dict] = []


def stage(number: int, name: str, frame: pd.DataFrame,
          note: str = "", **extra) -> None:
    """Record and print one stage, so the report can quote the counts."""
    entry = {"stage": number, "name": name, "rows": int(len(frame)),
             "columns": int(frame.shape[1])}
    entry.update(extra)
    if note:
        entry["note"] = note
    log.append(entry)
    print(f"  {number}. {name:<42} {len(frame):>7,} rows x "
          f"{frame.shape[1]:>2} cols")
    if note:
        for line in note.split("\n"):
            print(f"       {line}")


# ---------------------------------------------------------------------------
def classify_fee_committee(value: object) -> str:
    """Record whether a fee-collecting water committee was documented.

    The raw `pay` field takes two non-missing values on this census:

        Water Committee Collects Fees   28,601
        No tarrif                            1   (sic)
        missing                         48,446

    There is no "does not pay" group to compare against, only "a committee was
    recorded" and "nothing was recorded", so the variable is named for what it
    observes. The single "No tarrif" row joins the no-record level.

    The comparison group therefore mixes points with no tariff arrangement
    with points where the surveyor did not ask, so a difference in failure
    rates is partly about management and partly about survey completeness.
    That is noted wherever the column is used.
    """
    if not isinstance(value, str) or not value.strip():
        return "no_record"
    text = value.strip().lower()
    if "collect" in text and "fee" in text:
        return "fee_committee"
    return "no_record"


def main() -> None:
    print("=" * 74)
    print("Cleaning the water point panel")
    print("=" * 74)

    raw = pd.read_csv(config.RAW_CSV, low_memory=False)
    stage(0, "raw as collected", raw)

    report: dict[str, object] = {}

    # -- 1. scope to the census ---------------------------------------------
    by_source = raw.copy()
    by_source["_broken"] = by_source["status_clean"].isin(BROKEN_LEVELS)
    frame_table = (by_source.groupby("source")
                   .agg(rows=("_broken", "size"),
                        broken_pct=("_broken", "mean"),
                        districts=(config.DISTRICT_COL, "nunique"))
                   .sort_values("rows", ascending=False))
    frame_table["broken_pct"] = (frame_table["broken_pct"] * 100).round(1)
    report["source_profile"] = {
        str(idx): {"rows": int(r.rows), "broken_pct": float(r.broken_pct),
                   "districts": int(r.districts)}
        for idx, r in frame_table.iterrows()
    }
    all_broken = [s for s, r in frame_table.iterrows() if r.broken_pct == 100.0]
    report["sources_reporting_100pct_broken"] = all_broken
    report["n_sources_reporting_100pct_broken"] = len(all_broken)

    frame = raw[raw["source"] == CENSUS_SOURCE].copy()
    stage(1, "scoped to the census", frame,
          note=(f"{len(all_broken)} of {raw['source'].nunique()} sources report "
                f"EXACTLY 100% non-functional: they are repair target lists, "
                f"not surveys.\n"
                f"Pooling them would make `source` the strongest predictor and "
                f"the model useless in deployment,\n"
                f"because a point the officer wants to rank has no filer. "
                f"Excluded: {len(raw) - len(frame):,} rows."),
          excluded_rows=int(len(raw) - len(frame)),
          census_source=CENSUS_SOURCE)

    # -- 2. drop uninformative and deduplicate ------------------------------
    constant = [c for c in frame.columns if frame[c].nunique(dropna=True) <= 1]
    flagged_duplicates = int(
        frame["is_duplicate"].astype(str).str.lower().eq("true").sum())
    frame["publisher_flagged_duplicate"] = (
        frame["is_duplicate"].astype(str).str.lower().eq("true"))
    frame = frame.drop(columns=[c for c in constant if c != "is_duplicate"],
                       errors="ignore")
    frame = frame.drop(columns=["is_duplicate"], errors="ignore")

    before = len(frame)
    frame["report_date"] = pd.to_datetime(frame["report_date"], errors="coerce")
    frame = (frame.sort_values("report_date")
                  .drop_duplicates(subset="wpdx_id", keep="last")
                  .reset_index(drop=True))
    stage(2, "deduplicated on wpdx_id", frame,
          note=(f"`is_latest` was True for every row, so it carries no "
                f"information and is dropped with the other {len(constant)} "
                f"constant columns.\n"
                f"{flagged_duplicates:,} rows carry the publisher's own "
                f"duplicate flag; that flag is KEPT as a column so the "
                f"sensitivity\nanalysis can refit without them. Removed "
                f"{before - len(frame):,} same-id rows, keeping the most "
                f"recent report."),
          removed=int(before - len(frame)),
          constant_columns_dropped=constant,
          publisher_flagged_duplicates=flagged_duplicates)

    # -- 3. define the target, and record the disagreement ------------------
    unmapped = sorted(set(frame["status_clean"].dropna().unique())
                      - BROKEN_LEVELS - FUNCTIONAL_LEVELS)
    if unmapped:
        raise SystemExit(
            f"status_clean contains levels this script does not map: "
            f"{unmapped}. Decide where each belongs and record the decision; "
            f"do not let an unmapped level fall silently into the negative "
            f"class.")

    frame[config.TARGET] = frame["status_clean"].isin(BROKEN_LEVELS).astype(int)
    from_status_id = (frame["status_id"] == config.STATUS_BROKEN).astype(int)
    disagreement = int((frame[config.TARGET] != from_status_id).sum())
    crosstab = pd.crosstab(frame["status_clean"], frame["status_id"])

    # An alternative target, carried so the choice can be tested.
    # "Functional, not in use" means the hardware works and the water is not
    # being drunk: a failure to a community, not to an engineer. Both
    # definitions are kept and train_stat.py refits on each.
    #
    # Registered in config.TARGET_COLUMNS so no later module mistakes a target
    # for a feature.
    frame["is_broken_or_unused"] = (
        frame[config.TARGET].astype(bool)
        | frame["status_clean"].eq("Functional, not in use")).astype(int)

    # The composition of the negative class is a finding in itself. There is
    # no plain "Functional" level in this census: of 63,615 points counted as
    # working, 61,824 (97.2%) are "Functional, needs repair". The model
    # separates total failure from degraded-but-working, not from healthy, so
    # a triage list built on this target de-prioritises 61,824 points a
    # surveyor had already flagged.
    negative = frame.loc[frame[config.TARGET] == 0, "status_clean"]
    report["negative_class_composition"] = {
        "rows": int(len(negative)),
        "levels": {str(k): int(v) for k, v in negative.value_counts().items()},
        "needs_repair_share_of_negative_pct": round(
            float(negative.eq("Functional, needs repair").mean() * 100), 2),
        "plain_functional_rows": int(negative.eq("Functional").sum()),
        "finding": ("no plain 'Functional' level exists in this census, so the "
                    "contrast being modelled is total failure versus "
                    "degraded-but-working, not failure versus healthy"),
    }
    report["alternative_target"] = {
        "column": "is_broken_or_unused",
        "definition": "is_broken OR status_clean == 'Functional, not in use'",
        "rows": int(frame["is_broken_or_unused"].sum()),
        "pct": round(float(frame["is_broken_or_unused"].mean() * 100), 2),
        "why": ("'not in use' is a failure to the community and not to an "
                "engineer; the disagreement is tested in train_stat.py rather "
                "than settled by assertion"),
    }

    report["target_definition"] = {
        "derived_from": "status_clean",
        "broken_levels": sorted(BROKEN_LEVELS),
        "functional_levels": sorted(FUNCTIONAL_LEVELS),
        "broken_rows": int(frame[config.TARGET].sum()),
        "broken_pct": round(float(frame[config.TARGET].mean() * 100), 2),
        "broken_pct_if_status_id_used": round(
            float(from_status_id.mean() * 100), 2),
        "rows_where_encodings_disagree": disagreement,
        "crosstab_status_clean_by_status_id": {
            str(i): {str(c): int(v) for c, v in row.items()}
            for i, row in crosstab.iterrows()},
    }
    stage(3, "target defined from status_clean", frame,
          note=(f"broken = {frame[config.TARGET].sum():,} "
                f"({frame[config.TARGET].mean() * 100:.2f}%). Using status_id "
                f"instead would give "
                f"{from_status_id.mean() * 100:.2f}%.\n"
                f"The two encodings disagree on {disagreement:,} rows. "
                f"`Functional, needs repair` stays NEGATIVE: it is "
                f"{report['negative_class_composition']['needs_repair_share_of_negative_pct']:.1f}%"
                f" of the negative class, and there is no plain `Functional`\n"
                f"level in this census at all - so the contrast modelled is "
                f"total failure vs degraded-but-working, not failure vs "
                f"healthy.\nCalling needs-repair broken would make the target "
                f"97.7% positive and answer a maintenance question rather "
                f"than 'is water coming out today'.\n"
                f"The alternative that CAN be tested is "
                f"`is_broken_or_unused` ({report['alternative_target']['pct']}%), "
                f"built here and refitted in train_stat.py."),
          broken_pct=round(float(frame[config.TARGET].mean() * 100), 2),
          encoding_disagreement=disagreement)

    # -- 4. validity checks -------------------------------------------------
    year = pd.to_numeric(frame["install_year"], errors="coerce")
    impossible_future = year > config.INSTALL_YEAR_MAX
    impossible_past = year < config.INSTALL_YEAR_MIN
    frame["install_year_invalid"] = (impossible_future | impossible_past)
    frame["install_year_clean"] = year.where(~frame["install_year_invalid"])

    lat = pd.to_numeric(frame["lat_deg"], errors="coerce")
    lon = pd.to_numeric(frame["lon_deg"], errors="coerce")
    outside = ~(lat.between(LAT_MIN, LAT_MAX) & lon.between(LON_MIN, LON_MAX))

    distance_cols = [c for c in frame.columns if c.startswith("distance_to_")]
    negative_distance = pd.Series(False, index=frame.index)
    for col in distance_cols:
        negative_distance |= pd.to_numeric(frame[col], errors="coerce") < 0

    checks = {
        "install_year_missing": int(year.isna().sum()),
        "install_year_future": int(impossible_future.sum()),
        "install_year_future_values": sorted(
            {int(v) for v in year[impossible_future].dropna().unique()}),
        "install_year_before_1900": int(impossible_past.sum()),
        "coordinates_outside_uganda": int(outside.sum()),
        "negative_distances": int(negative_distance.sum()),
        "duplicate_wpdx_id": int(frame["wpdx_id"].duplicated().sum()),
        "target_missing": int(frame[config.TARGET].isna().sum()),
    }
    report["validity_checks"] = checks
    before = len(frame)
    frame = frame[~outside].reset_index(drop=True)
    stage(4, "validity checks", frame,
          note=(f"install_year: {checks['install_year_missing']:,} missing, "
                f"{checks['install_year_future']} impossible "
                f"{checks['install_year_future_values']} -> FLAGGED, not "
                f"clipped.\n"
                f"{checks['coordinates_outside_uganda']:,} rows fell outside "
                f"Uganda's bounding box and are removed: a coordinate error "
                f"cannot be flagged\nand still used, because every "
                f"accessibility feature derives from it. "
                f"{checks['negative_distances']} negative distances."),
          removed_outside_uganda=int(before - len(frame)))

    # -- 5. missingness as information --------------------------------------
    sparse = []
    for col in list(frame.columns):
        if frame[col].notna().mean() < 0.10 and col != config.TARGET:
            sparse.append(col)
    frame = frame.drop(columns=sparse, errors="ignore")

    frame["fee_committee"] = (frame["pay"].map(classify_fee_committee)
                              if "pay" in frame else "no_record")
    for col in CATEGORICAL_WITH_UNKNOWN:
        if col in frame.columns:
            frame[col] = frame[col].fillna(UNKNOWN).replace("", UNKNOWN)

    missing_profile = {c: round(float(frame[c].isna().mean() * 100), 1)
                       for c in frame.columns}
    report["dropped_too_sparse"] = sparse
    report["missing_pct_after"] = missing_profile
    stage(5, "missingness handled", frame,
          note=(f"Dropped as unusably sparse (<10% present): "
                f"{sparse if sparse else 'none'}.\n"
                f"`water_tech_clean`, `management_clean`, `water_source_clean` "
                f"and the collapsed `pay_class` get an explicit 'Unknown' "
                f"level\nrather than losing the rows: whether a surveyor "
                f"recorded the tariff is itself informative, and dropping "
                f"those rows\nwould discard two-thirds of the census."),
          dropped_sparse=sparse)

    # -- 6. failed-merge check ----------------------------------------------
    mapping = (frame[[config.DISTRICT_COL, config.REGION_COL]]
               .drop_duplicates())
    multi_region = (mapping.groupby(config.DISTRICT_COL)[config.REGION_COL]
                    .nunique())
    offenders = multi_region[multi_region > 1]
    before = len(frame)
    merged = frame.merge(mapping, on=[config.DISTRICT_COL, config.REGION_COL],
                         how="left", validate="many_to_one")
    merge_ok = (len(merged) == before
                and int(merged[config.REGION_COL].isna().sum()) == 0
                and offenders.empty)
    report["failed_merge_check"] = {
        "districts": int(frame[config.DISTRICT_COL].nunique()),
        "districts_mapping_to_more_than_one_region": int(len(offenders)),
        "offending_districts": offenders.index.tolist(),
        "rows_before": int(before),
        "rows_after": int(len(merged)),
        "rows_with_no_region": int(merged[config.REGION_COL].isna().sum()),
        "passed": bool(merge_ok),
    }
    if not merge_ok:
        raise SystemExit(
            f"FAILED MERGE CHECK: districts mapping to more than one region: "
            f"{offenders.index.tolist()}; rows {before} -> {len(merged)}. A "
            f"many-to-many join here would duplicate rows and inflate every "
            f"count downstream. Fix the mapping before continuing.")
    stage(6, "failed-merge check passed", frame,
          note=(f"{frame[config.DISTRICT_COL].nunique()} districts, each "
                f"mapping to exactly one region; row count unchanged by the "
                f"join and no row lost its region."))

    # -- 7. feature engineering, in named groups ---------------------------
    groups: dict[str, list[str]] = {}

    # Two ages, and the difference between them matters.
    #
    # age_years is the age of the asset today: planning year minus install
    # year. For a point nobody has surveyed, today is the only reference date
    # available, so this is the number the officer has when scheduling a crew.
    #
    # age_at_report is the age on the day the status was recorded. That is the
    # number that explains the status, and the one the models use.
    #
    # Statuses here were recorded between 2010-03-31 and 2015-03-13, so a
    # fixed 2026 reference overstates age-at-observation by 11 to 16 years,
    # and by a different amount per row depending on when the surveyor
    # arrived. Two points installed in the same year, surveyed in 2010 and
    # 2015, would get identical ages although the second had five more years
    # of wear. A wear curve fitted on that mixes survey vintage into the age
    # coefficient.
    #
    # So the model learns failure against age-at-observation and is served
    # age-as-of-today. Both are known without seeing the outcome, so this is
    # time alignment, not leakage. Using report_year itself as a predictor
    # would be leakage, since an unsurveyed point has no report date; it is
    # built here for the explanatory model and the availability split in
    # train_stat.py, and listed in the leakage register.
    reference_year = config.INSTALL_YEAR_MAX
    frame["report_year"] = pd.to_datetime(
        frame["report_date"], errors="coerce").dt.year
    frame["age_years"] = reference_year - frame["install_year_clean"]
    frame["age_at_report"] = frame["report_year"] - frame["install_year_clean"]
    frame["age_missing"] = frame["age_years"].isna()
    # Age is left missing rather than median-filled. The pipeline imputes
    # inside each fold and the indicator carries the missingness, which is
    # itself predictive: unrecorded install dates cluster in older schemes.
    frame["age_decade"] = (frame["age_years"] // 10).clip(upper=5)
    frame["age_at_report_decade"] = (frame["age_at_report"] // 10).clip(upper=5)
    # A negative age means the point was recorded as installed after it was
    # surveyed: a data-entry error in one of the two dates. Flagged and
    # counted rather than clipped to zero.
    frame["age_at_report_impossible"] = frame["age_at_report"] < 0
    report["age_alignment"] = {
        "planning_reference_year": int(reference_year),
        "report_year_min": int(frame["report_year"].min()),
        "report_year_max": int(frame["report_year"].max()),
        "mean_age_today": float(frame["age_years"].mean()),
        "mean_age_at_report": float(frame["age_at_report"].mean()),
        "mean_overstatement_years": float(
            (frame["age_years"] - frame["age_at_report"]).mean()),
        "overstatement_spread_years": float(
            (frame["age_years"] - frame["age_at_report"]).std()),
        "rows_with_impossible_age_at_report": int(
            frame["age_at_report_impossible"].sum()),
        "note": ("age_at_report is the modelling variable; age_years is what "
                 "deployment supplies. The gap is not constant across rows, "
                 "which is why the distinction matters."),
    }
    groups["age"] = ["age_at_report", "age_years", "age_missing",
                     "age_decade", "age_at_report_decade"]

    # One supply type, not two near-identical variables.
    #
    # water_tech_clean and water_source_clean are very nearly the same
    # attribute. Cross-tabulated on this census:
    #
    #   Afridev hand pump  -> Borehole/Tubewell      24,530 of 24,572 (99.8%)
    #   Public Tapstand    -> source "Unknown"       13,772 of 13,880 (99.2%)
    #   Kiosk              -> source "Unknown"            817 of 823  (99.3%)
    #   technology Unknown -> Protected Well (62.7%) or Rainwater (37.3%),
    #                         never a borehole
    #
    # Fitting both gave variance inflation factors of 318, with an odds ratio
    # of 7.2 [2.8, 18.4] on the hand-pump term offset by 0.24 [0.09, 0.61] on
    # the borehole term: two large opposite coefficients for one physical
    # fact. The fit was fine, the parameterisation was not interpretable.
    #
    # The combined variable takes the technology where recorded and the source
    # where not. 158 rows (0.21%) hold a contradicting combination, such as an
    # Afridev pump on a protected well; those take their technology label.
    tech = frame["water_tech_clean"].fillna("Unknown")
    source = frame["water_source_clean"].fillna("Unknown")
    supply = pd.Series("Unrecorded", index=frame.index, dtype=object)
    supply[tech.str.startswith("Hand Pump")] = "Hand pump"
    supply[tech.eq("Public Tapstand")] = "Piped tapstand"
    supply[tech.eq("Kiosk")] = "Piped kiosk"
    unknown_tech = tech.eq("Unknown")
    supply[unknown_tech & source.eq("Protected Well")] = "Protected well"
    supply[unknown_tech & source.eq("Rainwater Harvesting")] = (
        "Rainwater harvesting")
    frame["supply_type"] = supply
    report["supply_type"] = {
        "reason": ("water_tech_clean and water_source_clean are near-"
                   "deterministic functions of each other; modelling both "
                   "produced VIFs of 318 and two offsetting coefficients for "
                   "one physical fact"),
        "levels": {str(k): int(v) for k, v in
                   frame["supply_type"].value_counts().items()},
        "rows_contradicting_the_pattern": int(
            (tech.str.startswith("Hand Pump")
             & ~source.eq("Borehole/Tubewell")).sum()
            + (tech.isin(["Public Tapstand", "Kiosk"])
               & ~source.eq("Unknown")).sum()),
        "originals_kept": ["water_tech_clean", "water_source_clean"],
        "note": ("the two originals are kept in the frame because the EDA "
                 "hypothesis H2 is stated about water technology; the MODELS "
                 "use supply_type"),
    }

    groups["technology"] = [c for c in
                            ("supply_type", "water_source_clean",
                             "water_tech_clean", "facility_type")
                            if c in frame.columns]
    groups["management"] = [c for c in ("management_clean", "fee_committee")
                            if c in frame.columns]

    for col in [c for c in frame.columns if c.startswith("distance_to_")]:
        frame[f"log_{col}"] = np.log1p(
            pd.to_numeric(frame[col], errors="coerce").clip(lower=0))
    groups["accessibility"] = [c for c in frame.columns
                               if c.startswith("log_distance_to_")]

    frame["is_urban_flag"] = (frame["is_urban"].astype(str).str.lower()
                              == "true")
    frame["cluster_size_num"] = pd.to_numeric(frame.get("cluster_size"),
                                              errors="coerce")
    groups["context"] = ["is_urban_flag", "cluster_size_num"]

    report["feature_groups"] = groups
    report["n_engineered_features"] = sum(len(v) for v in groups.values())
    stage(7, "features engineered in five groups", frame,
          note=(f"{report['n_engineered_features']} features in "
                f"{len(groups)} groups, so the ablation can remove GROUPS "
                f"rather than columns.\n"
                f"Distances are log1p-transformed: the raw scale runs from "
                f"metres to 50 km and the effect of the first kilometre is "
                f"not the\neffect of the fiftieth. NOTE: the district failure "
                f"rate is deliberately NOT built here - it would encode the "
                f"hold-out's\nanswer. It is computed inside the pipeline on "
                f"training districts only."),
          groups={k: len(v) for k, v in groups.items()})

    # -- 8. leakage columns removed ----------------------------------------
    present_leaky = [c for c in config.LEAKY_COLUMNS if c in frame.columns]
    frame = frame.drop(columns=present_leaky)
    report["leaky_columns_dropped"] = present_leaky
    stage(8, "leakage columns dropped", frame,
          note=(f"Dropped {len(present_leaky)}: {', '.join(present_leaky)}.\n"
                f"`status`, `status_clean` and `status_id` are three encodings "
                f"of the target; `report_date` stays for the explanatory "
                f"model only\nand is excluded from the predictive one, because "
                f"a point the officer has never surveyed has no report date."),
          dropped=present_leaky)

    # -- 9. write ----------------------------------------------------------
    frame.to_csv(config.CLEAN_CSV, index=False)
    report["final_rows"] = int(len(frame))
    report["final_columns"] = int(frame.shape[1])
    report["target"] = config.TARGET
    report["class_balance_pct"] = {
        "broken": round(float(frame[config.TARGET].mean() * 100), 2),
        "functional": round(float((1 - frame[config.TARGET].mean()) * 100), 2),
    }
    report["districts"] = int(frame[config.DISTRICT_COL].nunique())
    report["regions"] = int(frame[config.REGION_COL].nunique())
    report["stages"] = log
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["plausible_survey_sources_for_sensitivity"] = list(PLAUSIBLE_SURVEYS)

    out = config.DATA_PROCESSED / "cleaning_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    stage(9, "written", frame)
    print(f"\n  wrote {config.CLEAN_CSV.relative_to(config.ROOT)}")
    print(f"  wrote {out.relative_to(config.ROOT)}")
    print(f"\n  class balance: "
          f"{report['class_balance_pct']['broken']:.2f}% broken / "
          f"{report['class_balance_pct']['functional']:.2f}% functional")
    print(f"  {report['districts']} districts in "
          f"{report['regions']} regions")
    print(f"  majority-class accuracy baseline: "
          f"{report['class_balance_pct']['functional']:.2f}% "
          f"- this is why accuracy is not the headline metric")
    print("\nNext: python src/eda.py")


if __name__ == "__main__":
    main()
