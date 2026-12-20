"""Model card generated from the saved metrics (ADR-019).

The text lives in ``model_card_template.md`` (in Spanish, the language of the repository's reader
facing documents) with ``${name}`` placeholders. Every number is filled in here from
``reports/metrics/*.json`` or from the configuration, so the card cannot drift from the results.
Reading saved test results is reporting only: no decision is taken here.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

from creditrisk.config import REPO_ROOT, load_config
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
SMALL_GROUP = 1000  # groups with fewer accounts get a caveat
ATTRIBUTE = {
    "SEX": "sexo",
    "AGE_BAND": "edad",
    "EDUCATION": "educación",
    "MARRIAGE": "estado civil",
}


def _load(name: str, metrics_dir: Path | None) -> dict:
    if name not in SOURCES:
        raise ValueError(f"{name} is not a listed source of the model card")
    return load_metrics(name, metrics_dir)


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _share(value: float) -> str:
    return f"{100 * value:.0f}%"


def _interval(m: dict) -> str:
    return f"{m['estimate']:.3f} ({m['low']:.3f} a {m['high']:.3f})"


def _group(name: str) -> str:
    return GROUP.get(name, f"{name} años")


def _fairness_lines(fairness: dict) -> str:
    """One line per attribute: AUC and recall ranges, and groups whose calibration is off."""
    share = _share(fairness["settings"]["main_flag_share"])
    lines = []
    for attribute, rows in fairness["models"]["lightgbm"]["groups"].items():
        low = min(rows, key=lambda r: r["auc"])
        high = max(rows, key=lambda r: r["auc"])
        recalls = [r["recall"] for r in rows]
        off = [
            f"{_group(r['group'])} ({r['observed_to_expected']:.2f})"
            for r in rows
            if not r["observed_to_expected_band"][0] <= 1 <= r["observed_to_expected_band"][1]
        ]
        calibration = (
            "; observados / esperados fuera de la banda en " + ", ".join(off) if off else ""
        )
        small = [
            f"{_group(r['group'])}, {r['n']} cuentas y {r['defaults']} defaults"
            for r in rows
            if r["n"] < SMALL_GROUP
        ]
        caveat = f" Grupo pequeño ({'; '.join(small)}): cifras muy inciertas." if small else ""
        lines.append(
            f"- **{ATTRIBUTE[attribute].capitalize()}:** AUC de {low['auc']:.3f} "
            f"({_group(low['group'])}) a {high['auc']:.3f} ({_group(high['group'])}); "
            f"recall al marcar el {share} de {_pct(min(recalls))} a {_pct(max(recalls))}"
            f"{calibration}.{caveat}"
        )
    return "\n".join(lines)


def card_values(metrics_dir: Path | None = None) -> dict[str, str]:
    """Every placeholder of the template, formatted for the reader."""
    split = _load("split", metrics_dir)
    gbm = _load("pd_gbm_test", metrics_dir)
    logistic = _load("pd_logistic_test", metrics_dir)["models"]["champion"]["all_rows"]
    card = _load("scorecard_test", metrics_dir)
    stability = _load("stability_test", metrics_dir)
    loss = _load("expected_loss", metrics_dir)
    fairness = _load("fairness", metrics_dir)
    challenger = gbm["challenger"]["all_rows"]
    flag_20 = next(p for p in challenger["operating_points"] if p["point"] == "flag 20%")
    bands = card["all_rows"]["bands"]
    proxy = fairness["proxy_auc"]
    monitoring = load_config("project")["monitoring"]
    top = max(((a, g, v) for a, d in proxy.items() for g, v in d.items()), key=lambda t: t[2])
    return {
        "n_rows": f"{split['train']['n_rows'] + split['test']['n_rows']:,}",
        "n_train": f"{split['train']['n_rows']:,}",
        "n_test": f"{split['test']['n_rows']:,}",
        "default_rate": _pct(split["train"]["default_rate"]),
        "gbm_auc": _interval(challenger["auc"]),
        "gbm_ks": _interval(challenger["ks"]),
        "gbm_slope": f"{challenger['calibration']['calibration_slope']:.2f}",
        "gbm_mean_pd": _pct(challenger["mean_pd"]),
        "test_default_rate": _pct(challenger["default_rate"]),
        "gbm_recall_20": _pct(flag_20["recall"]),
        "gbm_precision_20": _pct(flag_20["precision"]),
        "logistic_auc": _interval(logistic["auc"]),
        "auc_difference": _interval(gbm["difference_challenger_minus_champion"]["all_rows"]["auc"]),
        "n_bands": str(len(bands)),
        "band_1_rate": _pct(bands[0]["default_rate"]),
        "band_last_rate": _pct(bands[-1]["default_rate"]),
        "psi_test": f"{max(stability['psi'].values()):.3f}",
        "ccf": _pct(loss["ASSUMPTIONS"]["ccf_reference"]),
        "lgd": _pct(loss["ASSUMPTIONS"]["lgd_reference"]),
        "flag_share": _share(fairness["settings"]["main_flag_share"]),
        "fairness_lines": _fairness_lines(fairness),
        "proxy_sex": f"{proxy['SEX']['female']:.3f}",
        "proxy_max": f"{top[2]:.3f}",
        "proxy_max_group": f"{ATTRIBUTE[top[0]]}: {_group(top[1])}",
        "psi_watch": str(monitoring["psi_watch"]),
        "psi_action": str(monitoring["psi_action"]),
        "auc_drop": str(monitoring["auc_drop"]),
    }


def render_model_card(metrics_dir: Path | None = None) -> str:
    """The card's text; raises KeyError if a placeholder has no value."""
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(card_values(metrics_dir))


def write_model_card(path: Path = OUTPUT, metrics_dir: Path | None = None) -> Path:
    """Write the card (default ``reports/model_card.md``) and return its path."""
    Path(path).write_text(render_model_card(metrics_dir), encoding="utf-8", newline="\n")
    return Path(path)
