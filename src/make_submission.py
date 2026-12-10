"""Build the submission archive, gated on the checks that already exist.

The gate is evaluate.py rather than a new set of rules. That module already
asserts the ten things that have to hold across milestones: one seed, one
access number, one target, one hold-out shared by the statistical and the
machine learning models, the GLM scoring identically in both, and so on.
Re-stating them here would create a second definition of "consistent" that
could drift from the first, so this script reads `evaluation_summary.json`
instead and refuses to package anything if a check failed - or if the summary
is older than the result files it summarises, since a stale pass is not a pass.

It also refuses:
  - the placeholder access numbers, since every output filename derives from
    them and a wrong one makes the archive unmarkable;
  - a `[VERIFY]` citation still in the report, which would be typeset into the
    submitted PDF where a source should be;
  - a notebook with a code cell carrying no output, or carrying a traceback;
  - a missing artefact, naming the command that produces it.

Each refusal prints the command that fixes it. Nothing is written unless every
check passes.

Run: python src/make_submission.py --dry-run   (inspect, write nothing)
     python src/make_submission.py             (build the archive)
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

import config

TREES = ("src", "app", "notebooks", "data", "models", "reports")
ROOT_FILES = ("README.md", "CONTRIBUTIONS.md", "PLAN.md", "requirements.txt")
SKIP_PARTS = ("__pycache__", ".ipynb_checkpoints", ".git")
SKIP_SUFFIXES = (".pyc", ".pyo", ".log")

PLACEHOLDER = "B35874_B36078"

ARTEFACTS = (
    ("reports", "{access}_report.pdf", "python src/make_report.py"),
    ("reports", "{access}_slides.pdf", "python src/make_report.py"),
    ("data/processed", "cleaning_report.json", "python src/clean.py"),
    ("data/processed", "eda_results.json", "python src/eda.py"),
    ("data/processed", "stat_results.json", "python src/train_stat.py"),
    ("data/processed", "ml_results.json", "python src/train_ml.py"),
    ("data/processed", "nlp_results.json", "python src/nlp.py"),
    ("data/processed", "evaluation_summary.json", "python src/evaluate.py"),
    ("notebooks", "notebook_build.json", "python src/make_notebooks.py"),
)


def artefact_problems() -> list[str]:
    problems = []
    for folder, pattern, command in ARTEFACTS:
        path = config.ROOT / folder / pattern.format(access=config.ACCESS)
        if not path.exists():
            problems.append(
                f"missing {folder}/{path.name} - run: {command}")
    return problems


def consistency_problems() -> list[str]:
    """Read evaluate.py's verdict instead of inventing a second one."""
    summary_path = config.DATA_PROCESSED / "evaluation_summary.json"
    if not summary_path.exists():
        return ["data/processed/evaluation_summary.json is missing - run: "
                "python src/evaluate.py"]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    problems = []
    checks = summary.get("verification", {}).get("checks", [])
    failed = [c for c in checks if not c.get("passed")]
    for check in failed:
        problems.append(
            f"cross-milestone check FAILED: {check['check']} "
            f"({check.get('detail')}). Fix the milestone that disagrees; "
            f"do not package around it.")
    if not checks:
        problems.append(
            "evaluation_summary.json records no checks, so nothing has been "
            "verified - run: python src/evaluate.py")

    # A pass recorded before the results it describes is not a pass.
    stale = [name for name in ("stat_results.json", "ml_results.json",
                               "nlp_results.json", "eda_results.json")
             if (config.DATA_PROCESSED / name).exists()
             and (config.DATA_PROCESSED / name).stat().st_mtime
             > summary_path.stat().st_mtime]
    if stale:
        problems.append(
            f"evaluation_summary.json is older than {', '.join(stale)}, so its "
            f"ten checks describe results that have since been recomputed - "
            f"run: python src/evaluate.py, then python src/make_notebooks.py "
            f"and python src/make_report.py")
    return problems


def notebook_problems() -> list[str]:
    problems = []
    notebooks = sorted(config.NOTEBOOKS.glob("*.ipynb"))
    if len(notebooks) != 4:
        problems.append(
            f"{len(notebooks)} notebook(s) present; the submission has four - "
            f"run: python src/make_notebooks.py")
    for path in notebooks:
        document = json.loads(path.read_text(encoding="utf-8"))
        code = [c for c in document["cells"] if c["cell_type"] == "code"]
        blank = [c for c in code if not c.get("outputs")]
        errors = [o for c in code for o in c.get("outputs", [])
                  if o.get("output_type") == "error"]
        if blank:
            problems.append(
                f"{path.name}: {len(blank)} of {len(code)} code cells have no "
                f"output - run: python src/make_notebooks.py")
        if errors:
            problems.append(
                f"{path.name}: a cell ended in {errors[0].get('ename')} - fix "
                f"it in src/make_notebooks.py and rebuild")
    return problems


def stale_bytecode_problems() -> list[str]:
    """Catch a cached `config` module that no longer matches config.py.

    CPython reuses `__pycache__/config.cpython-*.pyc` when the source file's
    size and modification time match what the cache recorded. Replacing the
    placeholder access numbers with real ones substitutes a string of the same
    length, so the size does not change, and if the edit lands inside the same
    timestamp granularity every script here goes on importing the old access
    numbers while config.py shows the new ones.

    The fix is to delete the cache. Finding it is the expensive part.
    """
    source = (config.ROOT / "src" / "config.py").read_text(encoding="utf-8")
    match = re.search(r'^ACCESS\s*=\s*["\']([^"\']+)["\']', source, re.M)
    if match and match.group(1) != config.ACCESS:
        return [
            f"src/config.py says ACCESS = {match.group(1)!r} but the imported "
            f"module says {config.ACCESS!r}. Python is serving a stale "
            f"__pycache__ entry, because the replacement string is the same "
            f"length as the one it replaced. Delete src/__pycache__ and "
            f"re-run the pipeline."]
    return []


def placeholder_problems() -> list[str]:
    problems = []
    if config.ACCESS == PLACEHOLDER:
        problems.append(
            f"config.ACCESS is still {PLACEHOLDER!r}. Set both members' real "
            f"access numbers in src/config.py and re-run the pipeline: every "
            f"output filename, and the archive's name, derive from it.")
    build = config.REPORTS / "build_report.json"
    if not build.exists():
        problems.append("reports/build_report.json is missing - run: "
                        "python src/make_report.py")
        return problems

    record = json.loads(build.read_text(encoding="utf-8"))
    for item in record.get("placeholders_to_resolve", []):
        problems.append(
            f"the report still carries a placeholder: {item} Resolve it "
            f"against the primary source, edit src/make_report.py, and "
            f"rebuild. A paraphrase formatted as a citation is worse than "
            f"no citation.")
    pages = record.get("report", {}).get("pages")
    if pages is not None and not 8 <= pages <= 12:
        problems.append(
            f"the report is {pages} pages; the exam requires 8-12 - adjust "
            f"the sections in src/make_report.py.")
    slides = record.get("deck", {}).get("slides")
    if slides is not None and slides > 15:
        problems.append(
            f"the deck has {slides} slides; the exam allows 15.")
    return problems


def manifest() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for name in ROOT_FILES:
        path = config.ROOT / name
        if path.exists():
            items.append((path, name))
    for tree in TREES:
        base = config.ROOT / tree
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if (path.is_file()
                    and not any(p in SKIP_PARTS for p in path.parts)
                    and path.suffix.lower() not in SKIP_SUFFIXES):
                arcname = str(path.relative_to(config.ROOT)).replace("\\", "/")
                items.append((path, arcname))
    return items


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    print(f"\nPACKAGING THE SUBMISSION ({config.ACCESS})")

    items = manifest()
    total = sum(path.stat().st_size for path, _ in items)
    grouped: dict[str, list[int]] = {}
    for path, arcname in items:
        key = arcname.split("/")[0] if "/" in arcname else "(root)"
        entry = grouped.setdefault(key, [0, 0])
        entry[0] += 1
        entry[1] += path.stat().st_size
    print(f"  {len(items)} files, {total / 1024 / 1024:.1f} MB uncompressed")
    for key, (count, size) in sorted(grouped.items()):
        print(f"    {key:12s} {count:4d} files  {size / 1024 / 1024:6.1f} MB")

    problems = (stale_bytecode_problems() + placeholder_problems()
                + artefact_problems() + consistency_problems()
                + notebook_problems())

    if problems:
        print(f"\n  {len(problems)} problem(s) block the submission:")
        for problem in problems:
            print(f"    - {problem}")
        if dry_run:
            print("\n  (--dry-run: nothing was written)")
            return
        raise SystemExit(
            "\n  Nothing was written. Every item above is a mark lost if it "
            "reaches the examiner, which is why the archive refuses to build "
            "around them.")

    print("\n  all checks pass: ten cross-milestone checks, four executed "
          "notebooks, both documents within their limits")
    if dry_run:
        print(f"  (--dry-run: would write "
              f"{config.submission_zip_name()}, nothing written)")
        return

    target = config.ROOT / config.submission_zip_name()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, arcname in items:
            archive.write(path, arcname)
    print(f"\n  wrote {target.name} "
          f"({target.stat().st_size / 1024 / 1024:.1f} MB compressed)")


if __name__ == "__main__":
    main()
