"""Compare the committed metrics with the ones a clean clone produces (ADR-023).

    python -m creditrisk.governance.reproducibility <folder of the clean clone> <kind>

Kinds of clone, each saved under its name in ``docs/evidence/reproducibility_check.json``:
- ``exact``: installed with ``requirements-lock.txt``, every notebook executed;
- ``latest``: installed with the newest versions available, every notebook executed;
- ``only_optbinning`` and ``only_numpy``: the exact versions except that library, in its newest
  version, with only the binning notebook executed. They look for the cause of a difference.

It reads the saved test results too, only to compare them: no decision is taken here.

The provenance block is left out of the comparison (the commit changes by design), but it tells
which files the notebooks wrote again. Exits with status 1 if a metric differs, or if no file was
written again, so that neither is missed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from creditrisk.config import REPO_ROOT
from creditrisk.reporting import METRICS_DIR

EVIDENCE_FILE = REPO_ROOT / "docs" / "evidence" / "reproducibility_check.json"
KINDS = ("exact", "latest", "only_optbinning", "only_numpy")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def differences(saved, rerun, path: str = "") -> list[dict]:
    """Every value that differs, with its path, both values and the relative size.

    ``rel_diff`` is None when there is no relative size: text, flags, missing keys or a saved zero.
    """
    if isinstance(saved, dict) and isinstance(rerun, dict):
        found = []
        for key in sorted(saved.keys() | rerun.keys()):
            where = f"{path}.{key}" if path else key
            if key in saved and key in rerun:
                found += differences(saved[key], rerun[key], where)
            else:
                found.append(
                    {
                        "path": where,
                        "saved": saved.get(key),
                        "rerun": rerun.get(key),
                        "rel_diff": None,
                    }
                )
        return found
    if isinstance(saved, list) and isinstance(rerun, list) and len(saved) == len(rerun):
        pairs = enumerate(zip(saved, rerun, strict=True))
        return [d for i, (a, b) in pairs for d in differences(a, b, f"{path}[{i}]")]
    both_numbers = _is_number(saved) and _is_number(rerun)
    if saved == rerun and (both_numbers or type(saved) is type(rerun)):
        return []
    rel_diff = abs(rerun - saved) / abs(saved) if both_numbers and saved else None
    return [{"path": path, "saved": saved, "rerun": rerun, "rel_diff": rel_diff}]


def visible_changes(found: list[dict]) -> list[dict]:
    """The differences a reader could see: not numeric, or a share or AUC at three decimals.

    Numbers above 1 in absolute value (amounts, counts) are judged by ``rel_diff`` instead: they
    count when they change by more than 0.1%.
    """
    visible = []
    for d in found:
        saved, rerun = d["saved"], d["rerun"]
        if not (_is_number(saved) and _is_number(rerun)):
            visible.append(d)
        elif abs(saved) <= 1:
            if round(saved, 3) != round(rerun, 3):
                visible.append(d)
        elif d["rel_diff"] > 0.001:
            visible.append(d)
    return visible


def _section(path: str) -> str:
    """The first three levels of a path, without list positions."""
    return ".".join(re.sub(r"\[\d+\]", "", path).split(".")[:3])


def compare_folders(saved_dir: Path, rerun_dir: Path, rerun_sha: str) -> dict[str, dict]:
    """Per metrics file: was it written again by the clone, and are its metrics identical?"""
    names = {p.stem for p in Path(saved_dir).glob("*.json")}
    if names != {p.stem for p in Path(rerun_dir).glob("*.json")}:
        raise ValueError("the two folders hold different files")
    result = {}
    for name in sorted(names):
        saved, rerun = (
            json.loads((Path(d) / f"{name}.json").read_text(encoding="utf-8"))
            for d in (saved_dir, rerun_dir)
        )
        found = differences(saved["metrics"], rerun["metrics"])
        result[name] = {
            "rerun": rerun["provenance"]["git_sha"] == rerun_sha,
            "identical": not found,
            "n_differences": len(found),
        }
        if found:
            sizes = [d["rel_diff"] for d in found if d["rel_diff"] is not None]
            result[name]["max_rel_diff"] = max(sizes) if sizes else None
            # Relative sizes mislead when the saved value is almost zero: keep the absolute one too.
            result[name]["max_abs_diff_up_to_1"] = max(
                (
                    abs(d["rerun"] - d["saved"])
                    for d in found
                    if d["rel_diff"] is not None and abs(d["saved"]) <= 1
                ),
                default=None,
            )
            result[name]["changed_sections"] = sorted({_section(d["path"]) for d in found})
            result[name]["visible_changes"] = visible_changes(found)
    return result


def check_clone(clone: Path) -> dict:
    """Evidence of one clone; raises ValueError if its notebooks wrote no metrics file."""
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=True
    ).stdout.strip()
    rerun_dir = clone / "reports" / "metrics"
    files = compare_folders(METRICS_DIR, rerun_dir, sha)
    rerun = [name for name, f in files.items() if f["rerun"]]
    if not rerun:
        # Seen once: the notebooks ran with the environment of another folder and wrote there.
        raise ValueError("no metrics file was written again in the clone: nothing was checked")
    saved = json.loads((rerun_dir / f"{rerun[0]}.json").read_text(encoding="utf-8"))
    return {
        "clone_git_sha": sha,
        "library_versions": saved["provenance"]["library_versions"],
        "n_notebooks_in_clone": len(list((clone / "notebooks").glob("*.ipynb"))),
        "n_files": len(files),
        "n_rerun": len(rerun),
        "n_rerun_identical": sum(files[name]["identical"] for name in rerun),
        "n_visible_changes": sum(len(f.get("visible_changes", [])) for f in files.values()),
        "not_rerun_by_the_notebooks": [name for name in files if name not in rerun],
        "files": files,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[1] not in KINDS:
        print(
            "Usage: python -m creditrisk.governance.reproducibility <clean clone> "
            + "|".join(KINDS)
        )
        return 2
    check = check_clone(Path(args[0]))
    evidence = {}
    if EVIDENCE_FILE.exists():
        evidence = json.loads(EVIDENCE_FILE.read_text(encoding="utf-8"))
    evidence["note"] = "Provenance, figures and notebook outputs are not compared."
    evidence[args[1]] = check
    EVIDENCE_FILE.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{check['n_rerun_identical']} of {check['n_rerun']} rerun files identical; saved evidence"
    )
    return 0 if all(f["identical"] for f in check["files"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
