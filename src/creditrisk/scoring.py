"""Score one hypothetical client with the published scorecard (Phase 14 app, ADR-021).

Nothing is fitted here. The client's raw fields go through the same feature code as the model
(``creditrisk.features.engineering``), and the score, band and reason codes come from the files
in ``artifacts/final/`` and ``config/reason_codes.yaml``.

Inputs, most recent month first (month 1 = September 2005):
- ``delayed``: whether the client paid late (status 1 or more) in August, July, June, May, April.
- ``bills``: statements of August .. April (``BILL_AMT2`` .. ``BILL_AMT6``), NT dollars.
- ``payments``: payments of September .. May (``PAY_AMT1`` .. ``PAY_AMT5``); each one pays the
  statement of the month before.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import pandas as pd

from creditrisk.config import load_config
from creditrisk.explain.contributions import points_shortfall, reason_codes, reason_text
from creditrisk.features.engineering import delinquency_history, payment_ratios
from creditrisk.models.scorecard import Scaling, assign_band, load_scorecard, points_by_feature
from creditrisk.reporting import load_metrics

N_INPUT_MONTHS = 5


@dataclass(frozen=True)
class Card:
    """The published scorecard and what the app shows next to it."""

    table: pd.DataFrame
    scaling: Scaling
    band_edges: list[int]
    band_rates: list[dict]  # out-of-fold training default rate of each band (ADR-014)
    reason_texts: dict[str, dict]
    train_default_rate: float  # the PD scale is anchored to this sample, not to a bank's portfolio

    @property
    def features(self) -> list[str]:
        return list(dict.fromkeys(self.table["feature"]))


@dataclass(frozen=True)
class Reason:
    feature: str
    text: str
    points_missing: int


@dataclass(frozen=True)
class ClientScore:
    points: pd.Series  # published points of each feature
    shortfall: pd.Series  # points missing against the best bin of each feature
    score: int  # higher = safer
    pd: float  # probability of default implied by the integer score
    band: int  # 1 = riskiest
    reasons: list[Reason]


def load_card() -> Card:
    """Read the scorecard, its bands and the reason-code texts."""
    table, scaling, edges = load_scorecard()
    rates = load_metrics("scorecard")["bands_oof"]
    default_rate = load_metrics("split")["train"]["default_rate"]
    return Card(table, scaling, edges, rates, load_config("reason_codes"), default_rate)


def load_examples() -> dict[str, dict]:
    """The hypothetical example clients of ``config/app_examples.yaml``."""
    return load_config("app_examples")["examples"]


def _number(name: str, value) -> float:
    """``value`` as a float; empty cells and text raise a ValueError that names the field."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: {value!r} is not a number") from None


def _check(name: str, values, minimum: float | None = None) -> list[float]:
    values = [_number(name, v) for v in values]
    if len(values) != N_INPUT_MONTHS:
        raise ValueError(f"{name}: expected {N_INPUT_MONTHS} months, got {len(values)}")
    if not all(isfinite(v) for v in values):
        raise ValueError(f"{name}: every value must be a finite number")
    if minimum is not None and min(values) < minimum:
        raise ValueError(f"{name}: values must be at least {minimum}")
    return values


def client_frame(limit: float, delayed, bills, payments) -> pd.DataFrame:
    """One row with the raw columns the scorecard features need (see the module docstring)."""
    limit = _number("limit", limit)
    if not isfinite(limit) or limit <= 0:
        raise ValueError("limit: the credit limit must be a positive number")
    delayed = list(delayed)
    if len(delayed) != N_INPUT_MONTHS:
        raise ValueError(f"delayed: expected {N_INPUT_MONTHS} months, got {len(delayed)}")
    row = {"LIMIT_BAL": limit}
    # Only "late or not" matters for the delay count, so a late month is recorded as status 1.
    row |= {f"PAY_{k}": int(bool(d)) for k, d in zip(range(2, 7), delayed, strict=True)}
    row |= dict(zip([f"BILL_AMT{k}" for k in range(2, 7)], _check("bills", bills), strict=True))
    row |= dict(
        zip([f"PAY_AMT{k}" for k in range(1, 6)], _check("payments", payments, 0), strict=True)
    )
    return pd.DataFrame([row])


def client_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The scorecard features of every row of ``frame`` (output of ``client_frame``)."""
    ratios = payment_ratios(frame)
    return pd.DataFrame(
        {
            "N_DELAY_MONTHS": delinquency_history(frame)["N_DELAY_MONTHS"],
            "PAY_RATIO_1": ratios["PAY_RATIO_1"],
            # As in build_features: the mean skips months with nothing to pay.
            "PAY_RATIO_MEAN": ratios.mean(axis=1),
            "LIMIT_BAL": frame["LIMIT_BAL"],
            "PAY_RATIO_4": ratios["PAY_RATIO_4"],
        },
        index=frame.index,
    )


def band_of(score: int, card: Card) -> int:
    """Score band (1 = riskiest); an edge belongs to the band above it."""
    return int(assign_band([score], card.band_edges)[0])


def score_client(features: pd.DataFrame, card: Card) -> ClientScore:
    """Points, score, PD, band and up to three reason codes of a one-row ``features`` frame."""
    if len(features) != 1:
        raise ValueError("score_client takes exactly one client")
    X = features[card.features]
    points = points_by_feature(card.table, X).iloc[0].astype(int)
    shortfall = points_shortfall(card.table, X).iloc[0].astype(int)
    total = int(points.sum())
    codes = reason_codes(card.table, X).iloc[0]
    reasons = [
        Reason(name, reason_text(name, X.iloc[0][name], card.reason_texts), int(shortfall[name]))
        for name in codes
        if name is not None
    ]
    return ClientScore(
        points=points,
        shortfall=shortfall,
        score=total,
        pd=float(card.scaling.pd_from_score(total)),
        band=band_of(total, card),
        reasons=reasons,
    )
