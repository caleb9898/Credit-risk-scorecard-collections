"""README generated from the saved metrics (ADR-023).

    python -m creditrisk.governance.readme

The text lives in ``readme_template.md`` with ``${name}`` placeholders; every result comes from
``reports/metrics/*.json`` or ``docs/evidence/``. Reading saved test results is reporting only: no
decision is taken here. A test checks that the committed README is the current output.
"""

from __future__ import annotations

import json
from pathlib import Path
from string import Template

from creditrisk.config import REPO_ROOT
from creditrisk.governance.formatting import interval, pct, pct_interval, share
from creditrisk.reporting import load_metrics

TEMPLATE = Path(__file__).with_name("readme_template.md")
OUTPUT = REPO_ROOT / "README.md"
REPRODUCIBILITY = REPO_ROOT / "docs" / "evidence" / "reproducibility_check.json"
CAPACITY = 0.2  # share of accounts flagged or contacted in the headline results
COST_RATIO = 5  # cost ratio (ASSUMPTION) of the headline saving
ALPHA = 0.05


def _millions(value: float) -> str:
    return f"{value / 1e6:,.0f}"


def _rate(row: dict, name: str) -> str:
    """A saved rate whose interval is stored as ``<name>_low`` and ``<name>_high``."""
    return pct_interval(row[name], row[f"{name}_low"], row[f"{name}_high"])


def _performance() -> dict[str, str]:
    gbm = load_metrics("pd_gbm_test")
    logistic_test = load_metrics("pd_logistic_test")
    logistic = logistic_test["models"]["champion"]["all_rows"]
    challenger = gbm["challenger"]["all_rows"]
    gap = gbm["difference_challenger_minus_champion"]["all_rows"]
    return {
        "gbm_auc": interval(challenger["auc"]),
        "gbm_ks": interval(challenger["ks"]),
        "logistic_auc": interval(logistic["auc"]),
        "logistic_ks": interval(logistic["ks"]),
        "auc_gap": interval(gap["auc"]),
        "ks_gap": interval(gap["ks"]),
        "status_gap": interval(logistic_test["auc_difference"]["all_rows"]),
        "gbm_mean_pd": pct(challenger["mean_pd"]),
        "test_default_rate": pct(challenger["default_rate"]),
        "gbm_slope": f"{challenger['calibration']['calibration_slope']:.2f}",
    }


def _bands() -> dict[str, str]:
    test = load_metrics("scorecard_test")["all_rows"]
    bands = test["bands"]
    unclear = [
        f"{i} y {i + 1}" for i, p in enumerate(test["neighbour_p_values"], start=1) if p > ALPHA
    ]
    return {
        "n_bands": str(len(bands)),
        "band_first": _rate(bands[0], "default_rate"),
        "band_last": _rate(bands[-1], "default_rate"),
        "unclear_bands": " ni entre las bandas ".join(unclear),
    }


def _collections() -> dict[str, str]:
    metrics = load_metrics("collections")
    empirical = metrics["EMPIRICAL"]
    capture = empirical["capture"]
    i = capture["capacities"].index(CAPACITY)

    gain = capture["differences"]["pd_lightgbm_minus_bucket_aug"]
    points = [100 * gain[k][i] for k in ("difference", "lower", "upper")]
    rates = empirical["transitions"]["main"]["periods"]["apr_aug"]["rates"]
    late = next(r for r in rates if r["state"] == "late_1_2")
    grid = [
        r for r in metrics["SIMULATION"]["grid"] if r["rule"] == "pd_lightgbm" and r["uplift"] > 0
    ]
    break_even = [r["break_even_cost"] for r in grid]
    contacted = [r["capacity"] for r in grid]
    effects = [u for u in metrics["ASSUMPTIONS"]["contact_effect_grid"] if u > 0]
    return {
        "capacity": share(CAPACITY),
        "capture_pd": pct(capture["rules"]["pd_lightgbm"]["capture"][i]),
        "capture_bucket": pct(capture["rules"]["bucket_aug"]["capture"][i]),
        "capture_gain": f"{points[0]:.1f} ({points[1]:.1f} a {points[2]:.1f})",
        "cure_rate": pct_interval(
            late["to_current"], late["to_current_lower"], late["to_current_upper"]
        ),
        "worsen_rate": pct_interval(late["worsen"], late["worsen_lower"], late["worsen_upper"]),
        "contact_low": share(min(contacted)),
        "contact_high": share(max(contacted)),
        "break_even_low": f"{min(break_even):,.0f}",
        "break_even_high": f"{max(break_even):,.0f}",
        "effect_low": share(min(effects)),
        "effect_high": share(max(effects)),
    }


def _policy() -> dict[str, str]:
    metrics = load_metrics("business_impact")
    model = metrics["models"]["lightgbm"]
    point = next(p for p in model["by_capacity"] if p["flag_share"] == CAPACITY)
    by_ratio = {r["ratio"]: r["saving"] for r in model["by_cost_ratio"]}
    saving = {k: 1000 * v for k, v in by_ratio[COST_RATIO].items()}
    last = {k: 1000 * v for k, v in by_ratio[max(by_ratio)].items()}
    return {
        "recall": _rate(point, "recall"),
        "rate_unflagged": _rate(point, "default_rate_unflagged"),
        "rate_all": pct(metrics["default_rate"]),
        "cost_ratio": str(COST_RATIO),
        "saving": f"{saving['estimate']:.0f} ({saving['low']:.0f} a {saving['high']:.0f})",
        "ratio_grid": ", ".join(str(r) for r in by_ratio),
        "ratio_last": str(max(by_ratio)),
        "saving_last": f"{last['estimate']:.1f} ({last['low']:.1f} a {last['high']:.1f})",
    }


def _expected_loss() -> dict[str, str]:
    metrics = load_metrics("expected_loss")
    assumed, losses = metrics["ASSUMPTIONS"], [r["el"] for r in metrics["sensitivity"]]
    return {
        "ccf": share(assumed["ccf_reference"]),
        "lgd": share(assumed["lgd_reference"]),
        "ccf_range": f"{share(min(assumed['ccf_grid']))} a {share(max(assumed['ccf_grid']))}",
        "lgd_range": f"{share(min(assumed['lgd_grid']))} a {share(max(assumed['lgd_grid']))}",
        "el": _millions(metrics["reference"]["el"]),
        "el_rate": pct(metrics["reference"]["el_rate"]),
        "el_low": _millions(min(losses)),
        "el_high": _millions(max(losses)),
        "el_times": f"{metrics['el_max_over_min']:.1f}",
    }


def _other() -> dict[str, str]:
    split = load_metrics("split")
    groups = {
        model: [r for rows in result["groups"].values() for r in rows]
        for model, result in load_metrics("fairness")["models"].items()
    }
    clear = {
        model: sum(r["calibration_p_holm"] < ALPHA for r in rows) for model, rows in groups.items()
    }
    parity = load_metrics("spark_parity")
    if not parity["parity_passed"]:
        raise ValueError("the README says the Spark parity passed, but the saved run failed")
    clones = json.loads(REPRODUCIBILITY.read_text(encoding="utf-8"))
    exact, latest = clones["exact"], clones["latest"]
    if exact["n_rerun_identical"] != exact["n_rerun"]:
        raise ValueError("the README says the exact versions give the same metrics; they do not")
    return {
        "n_rows": f"{split['train']['n_rows'] + split['test']['n_rows']:,}",
        "n_train": f"{split['train']['n_rows']:,}",
        "n_test": f"{split['test']['n_rows']:,}",
        "default_rate": pct(split["train"]["default_rate"]),
        "n_groups": str(len(groups["lightgbm"])),
        "n_clear": str(clear["lightgbm"]),
        "n_clear_logistic": str(clear["logistic"]),
        "n_spark_features": str(parity["n_features"]),
        "n_spark_rows": f"{parity['n_rows']:,}",
        "n_notebooks": str(exact["n_notebooks_in_clone"]),
        "n_rerun": str(exact["n_rerun"]),
        "n_identical_latest": str(latest["n_rerun_identical"]),
        "n_rerun_latest": str(latest["n_rerun"]),
        "n_visible_latest": str(latest["n_visible_changes"]),
        "clone_python": exact["library_versions"]["python"],
    }


def readme_values() -> dict[str, str]:
    """Every placeholder of the template, formatted for the reader."""
    return _performance() | _bands() | _collections() | _policy() | _expected_loss() | _other()


def render_readme() -> str:
    """The README's text; raises KeyError if a placeholder has no value."""
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(readme_values())


def main() -> None:
    OUTPUT.write_text(render_readme(), encoding="utf-8", newline="\n")
    print(f"saved {OUTPUT.name}")


if __name__ == "__main__":
    main()
