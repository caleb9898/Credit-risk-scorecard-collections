"""The model card is generated from the saved metrics: every number must come from them."""

import json
import re

import pytest

from creditrisk.config import REPO_ROOT
from creditrisk.governance import model_card

METRICS = REPO_ROOT / "reports" / "metrics"


@pytest.fixture(scope="module")
def card():
    if not (METRICS / "fairness.json").exists():
        pytest.skip("fairness.json is written by notebook 11")
    return model_card.render_model_card()


def _metrics(name):
    return json.loads((METRICS / f"{name}.json").read_text(encoding="utf-8"))["metrics"]


def test_every_placeholder_is_filled(card):
    assert "${" not in card and "$" not in card.replace("NT$", "")


def test_key_numbers_match_the_saved_metrics(card):
    gbm = _metrics("pd_gbm_test")["challenger"]["all_rows"]["auc"]
    logistic = _metrics("pd_logistic_test")["models"]["champion"]["all_rows"]["auc"]
    split = _metrics("split")
    assert f"{gbm['estimate']:.3f} ({gbm['low']:.3f} a {gbm['high']:.3f})" in card
    assert f"{logistic['estimate']:.3f} ({logistic['low']:.3f} a {logistic['high']:.3f})" in card
    assert f"{split['train']['n_rows']:,}" in card and f"{split['test']['n_rows']:,}" in card
    fairness = _metrics("fairness")
    married = next(
        r for r in fairness["models"]["lightgbm"]["groups"]["MARRIAGE"] if r["group"] == "married"
    )
    assert f"casados ({married['observed_to_expected']:.2f})" in card
    assert f"{fairness['proxy_auc']['SEX']['female']['auc']:.3f} para el sexo" in card


def test_the_cut_off_and_spark_sections_match_the_saved_metrics(card):
    policy = _metrics("business_impact")["models"]["lightgbm"]["by_capacity"]
    recall = next(p["recall"] for p in policy if p["flag_share"] == 0.2)
    assert f"captura el {100 * recall:.1f}%" in card
    assert f"{_metrics('spark_parity')['n_rows']:,} cuentas de train" in card
    assert "borrador" not in card and "SIMULACIÓN" in card


def test_the_card_names_its_owner_and_makes_no_compliance_claim(card):
    assert "Caleb Samaniego" in card
    text = card.lower()
    for word in ("cumple", "conforme a", "aprobado por", "certificad", "regulación vigente"):
        assert word not in text, word
    assert "no es una evaluación de cumplimiento" in text


def test_the_written_card_is_up_to_date(card):
    # reports/model_card.md must be the output of the current template and metrics.
    saved = (REPO_ROOT / "reports" / "model_card.md").read_text(encoding="utf-8")
    assert saved == card


def test_the_card_reads_only_listed_metrics_files():
    source = (REPO_ROOT / "src/creditrisk/governance/model_card.py").read_text(encoding="utf-8")
    names = set(re.findall(r'_load\("([a-z_]+)"', source))
    assert names <= set(model_card.SOURCES)
    assert "load_test" not in source
