"""Milestone 1: build the WASH document corpus (>= 300 required).

    python src/collect_text.py

Sources, both open and key-free:
  * World Bank Documents & Reports (WDS API) - project appraisals, implementation
    reports and sector studies on Ugandan water supply.
  * Europe PMC - peer-reviewed research on water point functionality, handpump
    sustainability, groundwater and WASH outcomes.

Privacy is handled by minimisation at collection time rather than redaction
afterwards: only a surrogate id, the source, the date, the title and the
abstract are stored. Author names, affiliations and contact details are not
requested from either API. The abstract text may still contain an incidental
e-mail address or URL, so those are tokenised.

A relevance audit runs before anything is written. Both queries name Uganda,
but each API matches on the whole record while only the abstract is stored, so
a document can satisfy the query without the stored text mentioning Uganda or
water. The audit measures that and drops the residue.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone

import pandas as pd

import config
from net import CollectionError, Session

# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------
# Several narrow queries rather than one broad one: each API ranks by its own
# relevance score and truncates, so four focused queries return a wider and
# more on-topic set.
# Each was checked against the API first. The WDS qterm behaves as an AND over
# terms, so "Uganda rural water supply functionality handpump" returns 0 while
# "Uganda rural water supply" returns 1,266. Totals are recorded beside each.
WORLDBANK_QUERIES = [
    "Uganda rural water supply",                 # 1,266 documents
    "Uganda water supply operation maintenance",  #   239
    "Uganda water supply small towns",            #   168
    "Uganda water sanitation hygiene",            #   145
    "Uganda water point functionality",           #    37
]

EUROPEPMC_QUERY = (
    '(Uganda) AND ("water point" OR "water points" OR handpump OR borehole '
    'OR "rural water" OR "water supply" OR "drinking water" OR sanitation '
    'OR WASH OR groundwater OR "water quality")'
)

# ---------------------------------------------------------------------------
# De-identification
# ---------------------------------------------------------------------------
# The tag pattern requires a letter after the optional slash and forbids "<"
# inside. The naive r"<[^>]+>" matches from the "<" of an inequality such as
# "(p < 0.05)" to the next real ">" and deletes everything between, and these
# abstracts do contain inequalities.
RE_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
RE_URL = re.compile(r"https?://\S+|www\.\S+")
# Telephone: at least nine digits with optional separators, excluding a bare
# four-digit year or year range. A looser digit-run pattern flags "2010-2015"
# as a phone number, which in a corpus full of project periods is most of the
# matches.
RE_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)")

# A document is kept if it names Uganda or is about water and sanitation:
# regional comparators are useful for themes, documents about neither are
# noise.
RE_UGANDA = re.compile(r"\buganda", re.I)
RE_TOPICAL = re.compile(
    r"water point|waterpoint|handpump|hand pump|borehole|\bwell\b|"
    r"water supply|drinking water|groundwater|sanitation|hygiene|\bwash\b|"
    r"latrine|water quality|water source|piped water|tapstand|standpipe",
    re.I,
)


def scrub(text: str) -> str:
    """Strip markup and tokenise contact details.

    URLs are removed before telephone numbers: a URL containing a long digit
    run would otherwise be partly matched as a phone number and leave a
    fragment behind.
    """
    if not isinstance(text, str):
        return ""
    text = RE_TAG.sub(" ", text)
    text = RE_EMAIL.sub(" [EMAIL] ", text)
    text = RE_URL.sub(" [URL] ", text)
    text = RE_PHONE.sub(" [PHONE] ", text)
    return re.sub(r"\s+", " ", text).strip()


def _abstract_text(value: object) -> str:
    """World Bank abstracts arrive as {'cdata!': '...'}; Europe PMC as a str."""
    if isinstance(value, dict):
        return str(value.get("cdata!", ""))
    return str(value or "")


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------
def collect_worldbank(session: Session, rows_per_page: int = 100,
                      max_pages: int = 5) -> list[dict]:
    print("\n  World Bank Documents & Reports")
    seen: set[str] = set()
    out: list[dict] = []
    for index, qterm in enumerate(WORLDBANK_QUERIES, start=1):
        print(f"    query {index}/{len(WORLDBANK_QUERIES)}: {qterm}")
        kept_before = len(out)
        for page in range(max_pages):
            payload = session.get_json(config.WORLDBANK_WDS_API, {
                "format": "json",
                "qterm": qterm,
                "rows": rows_per_page,
                "os": page * rows_per_page,
                "fl": "docdt,display_title,abstracts,docna",
            })
            documents = payload.get("documents", {})
            batch = {k: v for k, v in documents.items() if k != "facets"}
            if not batch:
                break
            for doc_id, doc in batch.items():
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                abstract = scrub(_abstract_text(doc.get("abstracts")))
                if len(abstract) < config.MIN_TEXT_CHARS:
                    continue
                out.append({
                    "doc_id": f"WB-{doc_id}",
                    "source": "World Bank Documents & Reports",
                    "date": str(doc.get("docdt", ""))[:10],
                    "title": scrub(str(doc.get("display_title", ""))),
                    "text": abstract,
                })
            if len(batch) < rows_per_page:
                break
        print(f"      kept {len(out) - kept_before} new documents "
              f"(running total {len(out)})")
    return out


def collect_europepmc(session: Session, page_size: int = 100,
                      max_pages: int = 8) -> list[dict]:
    print("\n  Europe PMC")
    out: list[dict] = []
    cursor = "*"
    for page in range(max_pages):
        payload = session.get_json(config.EUROPEPMC_API, {
            "query": EUROPEPMC_QUERY,
            "format": "json",
            "pageSize": page_size,
            "cursorMark": cursor,
            "resultType": "core",
        })
        if page == 0:
            print(f"    hitCount {int(payload.get('hitCount', 0)):,} "
                  f"(abstracts are not available for all of them)")
        results = payload.get("resultList", {}).get("result", [])
        if not results:
            break
        for record in results:
            abstract = scrub(_abstract_text(record.get("abstractText")))
            if len(abstract) < config.MIN_TEXT_CHARS:
                continue
            identifier = record.get("id") or record.get("pmid") or ""
            out.append({
                "doc_id": f"EPMC-{identifier}",
                "source": "Europe PMC",
                "date": str(record.get("firstPublicationDate", ""))[:10],
                "title": scrub(str(record.get("title", ""))),
                "text": abstract,
            })
        print(f"    page {page + 1}: {len(out):,} documents with usable "
              f"abstracts so far")
        next_cursor = payload.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return out


# ---------------------------------------------------------------------------
# Relevance audit
# ---------------------------------------------------------------------------
def relevance_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    blob = frame["title"].fillna("") + " " + frame["text"].fillna("")
    names_uganda = blob.str.contains(RE_UGANDA)
    topical = blob.str.contains(RE_TOPICAL)
    keep = names_uganda | topical

    audit = {
        "collected": int(len(frame)),
        "names_uganda": int(names_uganda.sum()),
        "names_uganda_pct": round(float(names_uganda.mean() * 100), 1),
        "topical_water_sanitation": int(topical.sum()),
        "both": int((names_uganda & topical).sum()),
        "dropped_neither": int((~keep).sum()),
        "retained": int(keep.sum()),
        "by_source_uganda_pct": {
            src: round(float(names_uganda[frame["source"] == src].mean() * 100), 1)
            for src in sorted(frame["source"].unique())
        },
    }

    print("\n  Relevance audit (measured, not assumed)")
    print(f"    name Uganda in the stored text   : "
          f"{audit['names_uganda']:,} ({audit['names_uganda_pct']:.1f}%)")
    for src, share in audit["by_source_uganda_pct"].items():
        print(f"        {src:<34}{share:>6.1f}%")
    print(f"    topical (water / sanitation)     : "
          f"{audit['topical_water_sanitation']:,}")
    print(f"    both                             : {audit['both']:,}")
    print(f"    dropped - neither Uganda nor WASH: {audit['dropped_neither']:,}")
    print(f"    retained                         : {audit['retained']:,}")
    return frame[keep].reset_index(drop=True), audit


def main() -> None:
    print("=" * 74)
    print("Collecting the WASH document corpus")
    print("=" * 74)

    session = Session()
    records = collect_worldbank(session) + collect_europepmc(session)
    if not records:
        raise CollectionError("both text sources returned nothing usable")

    frame = pd.DataFrame(records).drop_duplicates(subset="doc_id")
    frame = frame.drop_duplicates(subset="text")      # same abstract, two ids
    print(f"\n  {len(frame):,} unique documents before the audit")

    frame, audit = relevance_audit(frame)

    if len(frame) < config.MIN_TEXT_DOCS:
        raise SystemExit(
            f"FAIL: {len(frame):,} documents after the audit is below the "
            f"exam's minimum of {config.MIN_TEXT_DOCS}. Widen the query lists "
            f"in this file rather than loosening the audit - the floor is "
            f"there to make the corpus big enough to cluster, and relaxing "
            f"relevance to meet it defeats the purpose.")
    print(f"  PASS: {len(frame):,} documents against a minimum of "
          f"{config.MIN_TEXT_DOCS}")

    # Verify the de-identification actually worked, rather than trusting it.
    residual = {
        "email": int(frame["text"].str.contains(RE_EMAIL).sum()),
        "url": int(frame["text"].str.contains(RE_URL).sum()),
        "phone": int(frame["text"].str.contains(RE_PHONE).sum()),
        "html_tag": int(frame["text"].str.contains(RE_TAG).sum()),
    }
    print(f"  residual contact details after scrubbing: {residual}")
    if any(residual.values()):
        print("    NOTE: non-zero counts mean a pattern needs widening. "
              "Inspect the matches before submitting.")

    frame = frame.sort_values(["source", "doc_id"]).reset_index(drop=True)
    frame.to_csv(config.TEXT_CSV, index=False)
    digest = hashlib.sha256(config.TEXT_CSV.read_bytes()).hexdigest()
    print(f"\n  wrote {config.TEXT_CSV.relative_to(config.ROOT)} "
          f"({len(frame):,} documents, median "
          f"{int(frame['text'].str.len().median()):,} characters)")
    print(f"  sha256 {digest}")

    record = {
        "sources": ["World Bank Documents & Reports", "Europe PMC"],
        "endpoints": [config.WORLDBANK_WDS_API, config.EUROPEPMC_API],
        "worldbank_queries": WORLDBANK_QUERIES,
        "europepmc_query": EUROPEPMC_QUERY,
        "api_key_required": False,
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "documents": int(len(frame)),
        "fields_retained": list(frame.columns),
        "privacy": ("Minimisation at collection: no author names, "
                    "affiliations or contact details requested or stored. "
                    "Residual e-mails, URLs and telephone numbers tokenised."),
        "relevance_audit": audit,
        "residual_contact_details": residual,
        "sha256": digest,
        "exam_minimum_documents": config.MIN_TEXT_DOCS,
    }
    existing = {}
    if config.PROVENANCE_JSON.exists():
        existing = json.loads(config.PROVENANCE_JSON.read_text(encoding="utf-8"))
    existing["text_corpus"] = record
    config.PROVENANCE_JSON.write_text(json.dumps(existing, indent=2),
                                      encoding="utf-8")
    print(f"  recorded provenance in "
          f"{config.PROVENANCE_JSON.relative_to(config.ROOT)}")
    print("\nNext: python src/clean.py")


if __name__ == "__main__":
    try:
        main()
    except CollectionError as exc:
        print(f"\nCOLLECTION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
