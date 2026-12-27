"""Run the Streamlit app headless and check what it shows (Phase 14)."""

import pytest
from streamlit.testing.v1 import AppTest

from creditrisk import scoring
from creditrisk.config import REPO_ROOT

APP = str(REPO_ROOT / "app" / "streamlit_app.py")


def run_app() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def metric(app: AppTest, label: str) -> str:
    return next(m.value for m in app.metric if m.label.startswith(label))


def expected(client: dict) -> scoring.ClientScore:
    card = scoring.load_card()
    return scoring.score_client(scoring.client_features(scoring.client_frame(**client)), card)


def test_app_runs_and_shows_the_disclaimer():
    app = run_app()
    assert "Demostración metodológica" in app.warning[0].value


@pytest.mark.parametrize("key", ["bajo", "medio", "alto"])
def test_app_scores_each_example_like_the_library(key):
    app = run_app()
    example = scoring.load_examples()[key]
    app.selectbox[0].select(example["label"]).run()
    assert not app.exception
    result = expected(example["client"])
    assert metric(app, "Puntaje") == str(result.score)
    assert metric(app, "Banda") == str(result.band)
    assert metric(app, "PD") == f"{result.pd:.1%}"


def test_changing_an_input_changes_the_score():
    app = run_app()
    start = next(iter(scoring.load_examples().values()))["client"]  # first example is shown first
    assert metric(app, "Puntaje") == str(expected(start).score)
    app.checkbox[0].check().run()  # August: late
    client = {**start, "delayed": [True, *start["delayed"][1:]]}
    assert expected(client).score != expected(start).score
    assert metric(app, "Puntaje") == str(expected(client).score)
    app.number_input[0].set_value(500_000).run()
    client["limit"] = 500_000
    assert metric(app, "Puntaje") == str(expected(client).score)
