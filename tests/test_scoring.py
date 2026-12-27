"""Known-answer and edge-case tests for scoring one hypothetical client (Phase 14 app)."""

import numpy as np
import pandas as pd
import pytest

from creditrisk import scoring
from creditrisk.data.split import load_train
from creditrisk.features.engineering import build_features
from creditrisk.models.scorecard import score

# A client in the best bin of every feature: high limit, no delays, pays more than each statement.
BEST = {
    "limit": 500_000,
    "delayed": [False] * 5,
    "bills": [10_000] * 5,
    "payments": [20_000] * 5,
}
# Hand-checked against artifacts/final/scorecard_points.csv: limit bin [45000, 75000) = 110,
# one delay = 93, payment ratio 0.1 gives 119 (Sep), 118 (Jun) and 119 (mean). Total 559.
KNOWN = {
    "limit": 50_000,
    "delayed": [False, False, True, False, False],
    "bills": [10_000] * 5,
    "payments": [1_000] * 5,
}


@pytest.fixture(scope="module")
def card():
    return scoring.load_card()


def score_of(card, client):
    return scoring.score_client(scoring.client_features(scoring.client_frame(**client)), card)


def test_best_client_gets_the_top_score_and_no_reasons(card):
    result = score_of(card, BEST)
    assert result.score == 685
    assert result.reasons == []
    assert (result.shortfall == 0).all()


def test_known_client(card):
    result = score_of(card, KNOWN)
    assert result.points.to_dict() == {
        "N_DELAY_MONTHS": 93,
        "PAY_RATIO_1": 119,
        "PAY_RATIO_MEAN": 119,
        "LIMIT_BAL": 110,
        "PAY_RATIO_4": 118,
    }
    assert result.score == 559
    assert result.band == 3  # edges 501, 556, 601, ...: 556 <= 559 < 601
    # Shortfalls against the best bins: 56, 12, 20, 30, 8 -> the three largest, largest first.
    assert [r.feature for r in result.reasons] == ["N_DELAY_MONTHS", "LIMIT_BAL", "PAY_RATIO_MEAN"]
    assert result.reasons[0].text == "Meses con atraso en el pago entre abril y agosto"
    assert result.reasons[0].points_missing == 56


def test_pd_is_the_pd_of_the_published_integer_score(card):
    result = score_of(card, KNOWN)
    assert result.pd == pytest.approx(card.scaling.pd_from_score(559))
    assert 0 < result.pd < 1


def test_no_statement_to_pay_uses_the_missing_bins_and_texts(card):
    # Zero and negative statements (credit balance) mean nothing to pay: the ratios are missing.
    client = {**KNOWN, "bills": [0, -500, 0, 0, 0]}
    features = scoring.client_features(scoring.client_frame(**client))
    assert features[["PAY_RATIO_1", "PAY_RATIO_4", "PAY_RATIO_MEAN"]].isna().all(axis=None)
    result = scoring.score_client(features, card)
    assert result.points[["PAY_RATIO_1", "PAY_RATIO_4", "PAY_RATIO_MEAN"]].tolist() == [
        117,
        117,
        107,
    ]
    texts = {r.feature: r.text for r in result.reasons}
    assert texts["PAY_RATIO_MEAN"] == "Sin estados de cuenta por pagar entre abril y agosto"


def test_mean_ratio_skips_months_with_nothing_to_pay():
    client = {
        **KNOWN,
        "bills": [10_000, 0, 10_000, 0, 10_000],
        "payments": [1_000, 0, 3_000, 0, 5_000],
    }
    features = scoring.client_features(scoring.client_frame(**client))
    assert features.loc[0, "PAY_RATIO_MEAN"] == pytest.approx(0.3)


def test_delayed_months_are_counted():
    client = {**KNOWN, "delayed": [True, False, True, True, False]}
    assert scoring.client_features(scoring.client_frame(**client)).loc[0, "N_DELAY_MONTHS"] == 3


def test_band_edge_belongs_to_the_band_above(card):
    assert scoring.band_of(556, card) == 3
    assert scoring.band_of(555, card) == 2
    assert scoring.band_of(419, card) == 1
    assert scoring.band_of(685, card) == len(card.band_edges) + 1


def test_band_rates_match_the_published_edges(card):
    assert len(card.band_rates) == len(card.band_edges) + 1
    assert [b["band"] for b in card.band_rates] == list(range(1, len(card.band_edges) + 1 + 1))
    rates = [b["default_rate"] for b in card.band_rates]
    assert rates == sorted(rates, reverse=True)


def test_features_match_the_model_pipeline_on_training_rows(card):
    # The app builds the features from the same raw fields as the model: same values, same score.
    train = load_train().head(500)
    expected = build_features(train)[card.features]
    frames = [
        scoring.client_frame(
            limit=row["LIMIT_BAL"],
            delayed=[row[f"PAY_{k}"] >= 1 for k in range(2, 7)],
            bills=[row[f"BILL_AMT{k}"] for k in range(2, 7)],
            payments=[row[f"PAY_AMT{k}"] for k in range(1, 6)],
        )
        for _, row in train.iterrows()
    ]
    got = scoring.client_features(pd.concat(frames, ignore_index=True))
    pd.testing.assert_frame_equal(
        got.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False
    )
    scores = [scoring.score_client(got.iloc[[i]], card).score for i in range(len(got))]
    assert np.array_equal(scores, score(card.table, expected).to_numpy())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"limit": 0}, "limit"),
        ({"limit": float("nan")}, "limit"),
        ({"payments": [-1, 0, 0, 0, 0]}, "payments"),
        ({"bills": [1, 2, 3]}, "bills"),
        ({"delayed": [True] * 4}, "delayed"),
        ({"bills": [1, 2, float("inf"), 4, 5]}, "bills"),
        ({"bills": [1, None, 3, 4, 5]}, "bills"),
        ({"payments": ["abc", 0, 0, 0, 0]}, "payments"),
        ({"limit": None}, "limit"),
    ],
)
def test_invalid_inputs_are_rejected(change, message):
    with pytest.raises(ValueError, match=message):
        scoring.client_frame(**{**KNOWN, **change})


def test_examples_are_valid_clients(card):
    examples = scoring.load_examples()
    assert len(examples) >= 3
    for example in examples.values():
        score_of(card, example["client"])


def test_examples_are_not_rows_of_the_training_data():
    # The examples are written by hand (ADR-021); none may copy a client of the data.
    train = load_train()
    columns = [f"BILL_AMT{k}" for k in range(2, 7)] + [f"PAY_AMT{k}" for k in range(1, 6)]
    rows = set(map(tuple, train[columns].to_numpy(dtype=float)))
    for example in scoring.load_examples().values():
        client = example["client"]
        assert tuple(map(float, client["bills"] + client["payments"])) not in rows
