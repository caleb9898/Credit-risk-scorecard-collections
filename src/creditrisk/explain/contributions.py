"""Additive explanations of the two PD models (ADR-016).

- LightGBM: SHAP values in log-odds of default (``GbmModel.contributions``), also summed by
  feature family, because SHAP splits the credit between correlated features somewhat arbitrarily.
- Logistic scorecard: points by feature. Two references are used:
  - the best bin of each feature, for reason codes ("points the client is missing");
  - the training mean, which turns the points into the logistic model's linear SHAP values:
    centred points = -factor * coefficient * (WoE - mean WoE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from creditrisk.models.pipeline import WoeLogitModel
from creditrisk.models.scorecard import points_by_feature

# Every model feature belongs to one family of related variables.
FAMILIES: dict[str, str] = {
    "LIMIT_BAL": "credit_limit",
    **{f"UTIL_{k}": "utilisation" for k in range(1, 7)},
    "UTIL_MEAN": "utilisation",
    "UTIL_MAX": "utilisation",
    "UTIL_TREND": "utilisation",
    **{f"PAY_RATIO_{k}": "payment_ratio" for k in range(1, 6)},
    "PAY_RATIO_MEAN": "payment_ratio",
    "N_DELAY_MONTHS": "delay_history",
    "MAX_DELAY": "delay_history",
    "MONTHS_SINCE_DELAY": "delay_history",
    "INACTIVE": "inactive",
}


def by_family(contrib: pd.DataFrame, families: dict[str, str]) -> pd.DataFrame:
    """Sum the contributions of the features of each family; ``base`` is kept as it is.

    Families appear in the order of their first feature. The row totals do not change.
    """
    missing = [name for name in contrib.columns if name != "base" and name not in families]
    if missing:
        raise KeyError(f"No family for: {missing}")
    groups = [families.get(name, "base") for name in contrib.columns]
    return contrib.T.groupby(groups, sort=False).sum().T


def linear_contributions(
    model: WoeLogitModel, X: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """SHAP values of the logistic model: coefficient * (WoE - mean WoE on ``reference``).

    In log-odds of default. They add up to the log-odds minus its mean on ``reference``.
    """
    features = list(model.features_)
    coefs = model.result_.params[features]
    woe = model.binner_.transform(X)[features]
    mean_woe = model.binner_.transform(reference)[features].mean()
    return (woe - mean_woe) * coefs


def centred_points(table: pd.DataFrame, X: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Exact points of every feature minus their mean on ``reference`` (higher = safer)."""
    reference_mean = points_by_feature(table, reference, "points_exact").mean()
    return points_by_feature(table, X, "points_exact") - reference_mean


def points_shortfall(table: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Published points the client is missing in each feature, against its best bin (>= 0)."""
    points = points_by_feature(table, X)
    best = table.groupby("feature", sort=False)["points"].max()
    return best[points.columns] - points


def top_reasons(loss: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """For every row, the ``n`` columns with the largest positive ``loss``, largest first.

    Columns with a loss of zero or less are not reasons; the rest of the row is None. Ties keep the
    order of the columns.
    """
    values = loss.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :n]
    names = np.array(loss.columns, dtype=object)[order]
    names[np.take_along_axis(values, order, axis=1) <= 0] = None
    out = np.full((len(loss), n), None, dtype=object)  # more reasons asked than columns: None
    out[:, : names.shape[1]] = names
    columns = [f"reason_{k}" for k in range(1, n + 1)]
    return pd.DataFrame(out, index=loss.index, columns=columns, dtype=object)


def reason_codes(table: pd.DataFrame, X: pd.DataFrame, n: int = 3) -> pd.DataFrame:
    """The ``n`` features where the client loses most points against the best bin, largest first.

    Only features where the client is below the best bin count. Ties keep the order of the card.
    """
    return top_reasons(points_shortfall(table, X), n)


def reason_text(name: str, value, texts: dict[str, dict]) -> str:
    """Text of a reason code (``config/reason_codes.yaml``); its ``missing`` text if the value is
    missing and the feature has one."""
    entry = texts[name]
    return entry["missing"] if pd.isna(value) and "missing" in entry else entry["text"]


def rank_correlation(a, b) -> float:
    """Spearman rank correlation between two sequences of the same length."""
    return float(spearmanr(a, b).statistic)


def pick_examples(pd_hat: pd.Series, card_risk: pd.Series) -> dict[str, object]:
    """Accounts for the worked examples, chosen by fixed rules (first account on ties).

    - ``high_risk``: PD closest to the 95th percentile;
    - ``median``: PD closest to the median;
    - ``disagreement``: largest gap between the PD's percentile rank and the card's
      (``card_risk`` must grow with risk, e.g. minus the score).
    """
    gap = (pd_hat.rank(pct=True) - card_risk.rank(pct=True)).abs()
    return {
        "high_risk": (pd_hat - pd_hat.quantile(0.95)).abs().idxmin(),
        "median": (pd_hat - pd_hat.median()).abs().idxmin(),
        "disagreement": gap.idxmax(),
    }
