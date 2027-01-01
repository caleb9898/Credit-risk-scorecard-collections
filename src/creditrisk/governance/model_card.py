"""Model card generated from the saved metrics (ADR-019).

The text lives in ``model_card_template.md`` (in Spanish, the language of the repository's reader
facing documents) with ``${name}`` placeholders. The results quoted in the card (performance,
bands, fairness, assumptions, monitoring thresholds) are filled in here from
``reports/metrics/*.json`` or from the configuration. Reading saved test results is reporting only:
no decision is taken here, and only notebook 11 may call this module (checked by a test).
"""

from __future__ import annotations

from pathlib import Path
from string import Template

from creditrisk.config import REPO_ROOT, load_config
from creditrisk.governance.formatting import interval, pct, share
from creditrisk.reporting import load_metrics

TEMPLATE = Path(__file__).with_name("model_card_template.md")
OUTPUT = REPO_ROOT / "reports" / "model_card.md"
# Every metrics file the card reads.
SOURCES = (
    "split",
    "pd_gbm_test",
    "pd_logistic_test",
    "scorecard_test",
    "stability_test",
    "expected_loss",
    "fairness",
    "business_impact",
    "spark_parity",
)
GROUP = {
    "male": "hombres",
    "female": "mujeres",
    "graduate_school": "posgrado",
    "university": "universidad",
    "high_school": "secundaria",
    "others": "otros",
    "married": "casados",
    "single": "solteros",
}
ATTRIBUTE = {
    "SEX": "sexo",
    "AGE_BAND": "edad",
    "EDUCATION": "educación",
    "MARRIAGE": "estado civil",
}
SMALL_GROUP = 1000  # groups with fewer accounts get a caveat on their AUC and recall
ALPHA = 0.05  # level of the calibration tests


def _load(name: str, metrics_dir: Path | None) -> dict:
    if name not in SOURCES:
        raise ValueError(f"{name} is not a listed source of the model card")
    return load_metrics(name, metrics_dir)


def _group(name: str) -> str:
    return GROUP.get(name, f"{name} años")


def _listed(rows: list[dict]) -> str:
    return ", ".join(f"{_group(r['group'])} ({r['observed_to_expected']:.2f})" for r in rows)


def _fairness_lines(fairness: dict) -> str:
    """One line per attribute: AUC and recall ranges, and its calibration differences."""
    flag_share = share(fairness["settings"]["main_flag_share"])
    lines = []
    for attribute, rows in fairness["models"]["lightgbm"]["groups"].items():
        low = min(rows, key=lambda r: r["auc"])
        high = max(rows, key=lambda r: r["auc"])
        recalls = [r["recall"] for r in rows]
        clear = [r for r in rows if r["calibration_p_holm"] < ALPHA]
        marginal = [r for r in rows if r["calibration_p"] < ALPHA <= r["calibration_p_holm"]]
        calibration = ""
        if clear:
            calibration += f"; diferencia de calibración clara en {_listed(clear)}"
        if marginal:
            calibration += f"; marginal en {_listed(marginal)}"
        small = [
            f"{_group(r['group'])}, {r['n']} cuentas y {r['defaults']} defaults"
            for r in rows
            if r["n"] < SMALL_GROUP
        ]
        caveat = (
            f" Grupo pequeño ({'; '.join(small)}): su AUC y su recall son muy inciertos."
            if small
            else ""
        )
        lines.append(
            f"- **{ATTRIBUTE[attribute].capitalize()}:** AUC de {low['auc']:.3f} "
            f"({_group(low['group'])}) a {high['auc']:.3f} ({_group(high['group'])}); "
            f"recall al marcar el {flag_share} de {pct(min(recalls))} a {pct(max(recalls))}"
            f"{calibration}.{caveat}"
        )
    return "\n".join(lines)


def _logistic_auc_gaps(fairness: dict) -> str:
    """Groups whose logistic AUC gap has an interval that excludes zero."""
    found = [
        f"la de {_group(r['group'])}: {r['auc_gap']:+.3f} ({r['auc_gap_low']:+.3f} a "
        f"{r['auc_gap_high']:+.3f})"
        for rows in fairness["models"]["logistic"]["groups"].values()
        for r in rows
        if r["auc_gap_high"] < 0 or r["auc_gap_low"] > 0
    ]
    return "; ".join(found) if found else "ninguna"


def card_values(metrics_dir: Path | None = None) -> dict[str, str]:
    """Every placeholder of the template, formatted for the reader."""
    split = _load("split", metrics_dir)
    gbm = _load("pd_gbm_test", metrics_dir)
    logistic_test = _load("pd_logistic_test", metrics_dir)
    card = _load("scorecard_test", metrics_dir)
    stability = _load("stability_test", metrics_dir)
    loss = _load("expected_loss", metrics_dir)
    fairness = _load("fairness", metrics_dir)
    impact = _load("business_impact", metrics_dir)
    parity = _load("spark_parity", metrics_dir)
    if not parity["parity_passed"]:
        raise ValueError("the card says the Spark parity passed, but the saved run failed")
    logistic = logistic_test["models"]["champion"]["all_rows"]
    challenger = gbm["challenger"]["all_rows"]
    flag_20 = next(p for p in challenger["operating_points"] if p["point"] == "flag 20%")
    policy = next(p for p in impact["models"]["lightgbm"]["by_capacity"] if p["flag_share"] == 0.2)
    implied = policy["implied_ratio"]
    bands = card["all_rows"]["bands"]
    unclear = [
        f"{i + 1} y {i + 2}"
        for i, p in enumerate(card["all_rows"]["neighbour_p_values"])
        if p > ALPHA
    ]
    proxy = fairness["proxy_auc"]
    top = max(
        ((a, g, v["auc"]) for a, d in proxy.items() for g, v in d.items()), key=lambda t: t[2]
    )
    education = fairness["models"]["lightgbm"]["groups"]["EDUCATION"]
    education = [r for r in education if r["n"] >= SMALL_GROUP]
    safest = min(education, key=lambda r: r["default_rate"])
    riskiest = max(education, key=lambda r: r["default_rate"])
    groups = fairness["models"]["lightgbm"]["groups"].values()
    monitoring = load_config("project")["monitoring"]
    return {
        "n_rows": f"{split['train']['n_rows'] + split['test']['n_rows']:,}",
        "n_train": f"{split['train']['n_rows']:,}",
        "n_test": f"{split['test']['n_rows']:,}",
        "default_rate": pct(split["train"]["default_rate"]),
        "n_gbm_inputs": str(len(fairness["proxy_features"])),
        "n_logistic_inputs": str(len(logistic_test["frozen_models"]["champion"]["final_features"])),
        "gbm_auc": interval(challenger["auc"]),
        "gbm_ks": interval(challenger["ks"]),
        "gbm_slope": f"{challenger['calibration']['calibration_slope']:.2f}",
        "gbm_mean_pd": pct(challenger["mean_pd"]),
        "test_default_rate": pct(challenger["default_rate"]),
        "gbm_flag_share": share(flag_20["flag_rate"]),
        "gbm_recall_20": pct(flag_20["recall"]),
        "gbm_precision_20": pct(flag_20["precision"]),
        "logistic_auc": interval(logistic["auc"]),
        "auc_difference": interval(gbm["difference_challenger_minus_champion"]["all_rows"]["auc"]),
        "n_bands": str(len(bands)),
        "band_1_rate": pct(bands[0]["default_rate"]),
        "band_last_rate": pct(bands[-1]["default_rate"]),
        "band_caveat": (
            "las diferencias entre las bandas "
            + " y entre las bandas ".join(unclear)
            + " no son concluyentes (ADR-014)."
            if unclear
            else "todas las diferencias entre bandas vecinas son significativas (ADR-014)."
        ),
        "psi_test": f"{max(stability['psi'].values()):.3f}",
        "ccf": pct(loss["ASSUMPTIONS"]["ccf_reference"]),
        "lgd": pct(loss["ASSUMPTIONS"]["lgd_reference"]),
        "flag_share": share(fairness["settings"]["main_flag_share"]),
        "n_groups": str(sum(len(rows) for rows in groups)),
        "fairness_lines": _fairness_lines(fairness),
        "logistic_auc_gaps": _logistic_auc_gaps(fairness),
        "flag_low": pct(safest["flag_rate"]),
        "flag_low_group": _group(safest["group"]),
        "flag_low_rate": pct(safest["default_rate"]),
        "flag_high": pct(riskiest["flag_rate"]),
        "flag_high_group": _group(riskiest["group"]),
        "flag_high_rate": pct(riskiest["default_rate"]),
        "proxy_sex": f"{proxy['SEX']['female']['auc']:.3f}",
        "proxy_max": f"{top[2]:.3f}",
        "proxy_max_group": f"{ATTRIBUTE[top[0]]}: {_group(top[1])}",
        "policy_share": share(policy["flag_share"]),
        "policy_recall": f"{pct(policy['recall'])} ({pct(policy['recall_low'])} a "
        f"{pct(policy['recall_high'])})",
        "policy_rate_unflagged": pct(policy["default_rate_unflagged"]),
        "policy_implied_ratio": f"{implied['estimate']:.1f} ({implied['low']:.1f} a "
        f"{implied['high']:.1f})",
        "n_spark_features": str(parity["n_features"]),
        "n_spark_rows": f"{parity['n_rows']:,}",
        "psi_watch": str(monitoring["psi_watch"]),
        "psi_action": str(monitoring["psi_action"]),
        "auc_drop": str(monitoring["auc_drop"]),
        "calibration_z": str(monitoring["calibration_z"]),
    }


def render_model_card(metrics_dir: Path | None = None) -> str:
    """The card's text; raises KeyError if a placeholder has no value."""
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(card_values(metrics_dir))


def write_model_card(path: Path = OUTPUT, metrics_dir: Path | None = None) -> Path:
    """Write the card (default ``reports/model_card.md``) and return its path."""
    Path(path).write_text(render_model_card(metrics_dir), encoding="utf-8", newline="\n")
    return Path(path)
