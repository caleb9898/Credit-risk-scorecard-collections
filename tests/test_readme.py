"""The README is generated from the saved metrics: its numbers and links must hold."""

import json
import re

import pytest

from creditrisk.config import REPO_ROOT
from creditrisk.governance import readme
from creditrisk.reporting import load_metrics


@pytest.fixture(scope="module")
def text():
    return readme.render_readme()


def test_the_committed_readme_is_up_to_date(text):
    assert (REPO_ROOT / "README.md").read_text(encoding="utf-8") == text


def test_every_value_is_used_and_every_placeholder_is_filled(text):
    assert "${" not in text
    template = readme.TEMPLATE.read_text(encoding="utf-8")
    assert set(re.findall(r"\$\{(\w+)\}", template)) == set(readme.readme_values())


def test_the_template_has_no_typed_results():
    # A percentage, a decimal or a thousands figure in the template would be a number typed by hand.
    template = readme.TEMPLATE.read_text(encoding="utf-8")
    results = template.split("## Resultados")[1].split("## Limitaciones")[0]
    typed = re.findall(r"\d+(?:\.\d+)?%|\d+\.\d+|\d{1,3},\d{3}", results)
    assert set(typed) <= {"95%"}  # the confidence level


def test_key_numbers_match_the_saved_metrics(text):
    gbm = load_metrics("pd_gbm_test")
    for m in (
        gbm["challenger"]["all_rows"]["auc"],
        load_metrics("pd_logistic_test")["models"]["champion"]["all_rows"]["auc"],
        gbm["difference_challenger_minus_champion"]["all_rows"]["auc"],
    ):
        assert f"{m['estimate']:.3f} ({m['low']:.3f} a {m['high']:.3f})" in text
    assert f"{load_metrics('expected_loss')['reference']['el'] / 1e6:,.0f} millones" in text


def test_every_relative_link_points_to_a_file(text):
    methodology = (REPO_ROOT / "docs" / "methodology.md").read_text(encoding="utf-8")
    for folder, document in ((REPO_ROOT, text), (REPO_ROOT / "docs", methodology)):
        links = re.findall(r"\]\(([^)#]+)[^)]*\)", document)
        assert links
        for link in links:
            if not link.startswith("http"):
                assert (folder / link).exists(), link


def test_assumptions_and_simulations_are_labelled(text):
    assert "SUPUESTO" in text and "SIMULACIÓN" in text
    for word in ("estado del arte", "excelente", "innovador", "robusto"):
        assert word not in text.lower()


def test_the_reproducibility_statements_match_the_evidence():
    checks = json.loads(readme.REPRODUCIBILITY.read_text(encoding="utf-8"))
    for kind in ("exact", "latest"):
        for name in ("pd_logistic_test", "pd_gbm_test", "scorecard_test", "stability_test"):
            result = checks[kind]["files"][name]
            assert result["rerun"] and result["identical"], (kind, name)
