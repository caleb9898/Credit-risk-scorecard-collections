"""Turn the frozen logistic champion into a points table and score bands (ADR-014).

Nothing is re-estimated here: the scorecard is the logistic model of ADR-012 written as points.

    score = offset + factor * ln(odds),   odds = (1 - PD) / PD  (non-defaults per default)
    factor = pdo / ln(2),                 offset = base_score - factor * ln(base_odds)

A higher score means a SAFER client (negate it before using ``creditrisk.validation.metrics``).
Because ln(odds) = -(intercept + sum of coefficient * WoE), each bin of each feature gets

    points = -factor * coefficient * WoE + (offset - factor * intercept) / number of features

and a client's score is the sum of the points of their bins. The exact points reproduce the
model's PD; the published points are rounded to integers, which changes the PD slightly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from creditrisk.config import REPO_ROOT, load_config
from creditrisk.features.woe import MISSING_BIN
from creditrisk.models.pipeline import WoeLogitModel

ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "final"
POINTS_FILE = "scorecard_points.csv"
META_FILE = "scorecard_meta.json"


@dataclass(frozen=True)
class Scaling:
    """Score scale: ``base_score`` points at ``base_odds``, and ``pdo`` points double the odds."""

    base_score: float
    base_odds: float
    pdo: float

    @property
    def factor(self) -> float:
        return self.pdo / np.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * np.log(self.base_odds)

    def score_from_pd(self, pd_hat):
        """Score of a probability of default."""
        return self.offset + self.factor * np.log((1 - pd_hat) / pd_hat)

    def pd_from_score(self, score):
        """Probability of default implied by a score."""
        return 1 / (1 + np.exp((score - self.offset) / self.factor))


def project_scaling() -> Scaling:
    """The scale set in ``config/project.yaml``."""
    config = load_config("project")["scorecard"]
    return Scaling(config["base_score"], config["base_odds"], config["pdo"])


def points_table(model: WoeLogitModel, scaling: Scaling) -> pd.DataFrame:
    """One row per bin of every model feature, with its exact and integer points.

    A bin holds the values with ``lower <= value < upper``; the edges keep full precision, unlike
    the rounded ``bin`` label. ``is_missing`` marks the bin of missing values.
    """
    coefs = model.result_.params
    share = (scaling.offset - scaling.factor * coefs["const"]) / len(model.features_)
    rows = []
    for name in model.features_:
        if model.specs[name]["dtype"] != "numerical":
            raise ValueError(f"{name}: only numerical features are supported")
        bins = model.binner_.bins_[name]
        bounds = [-np.inf, *bins["edges"], np.inf]
        limits = dict(zip(bins["labels"], zip(bounds[:-1], bounds[1:], strict=True), strict=True))
        for label, row in model.binner_.binning_table(name).iterrows():
            lower, upper = limits.get(label, (np.nan, np.nan))
            exact = share - scaling.factor * coefs[name] * row["woe"]
            rows.append(
                {
                    "feature": name,
                    "bin": label,
                    "lower": lower,
                    "upper": upper,
                    "is_missing": label == MISSING_BIN,
                    "n_train": int(row["n"]),
                    "default_rate_train": row["event_rate"],
                    "woe": row["woe"],
                    "points_exact": exact,
                    "points": int(np.rint(exact)),
                }
            )
    return pd.DataFrame(rows)


def points_by_feature(table: pd.DataFrame, X: pd.DataFrame, column: str = "points") -> pd.DataFrame:
    """Points every client gets from each feature, looked up in the table only (no model).

    ``column`` is "points" (integers, the published card) or "points_exact".
    """
    out = {}
    for name, bins in table.groupby("feature", sort=False):
        regular = bins[~bins["is_missing"]]
        missing = bins.loc[bins["is_missing"], column]
        values = X[name].to_numpy(dtype=float)
        is_missing = np.isnan(values)
        if is_missing.any() and missing.empty:
            raise ValueError(f"{name}: missing values, but the scorecard has no bin for them")
        position = np.searchsorted(regular["lower"].to_numpy()[1:], values, side="right")
        points = regular[column].to_numpy()[position]
        out[name] = np.where(is_missing, missing.iloc[0], points) if len(missing) else points
    return pd.DataFrame(out, index=X.index)


def score(table: pd.DataFrame, X: pd.DataFrame, column: str = "points") -> pd.Series:
    """Total score of every client (higher = safer)."""
    return points_by_feature(table, X, column).sum(axis=1).rename("score")


# --- score bands --------------------------------------------------------------------------------


def assign_band(scores, edges: list[int]) -> np.ndarray:
    """Band of every score: 1 = lowest scores (riskiest). An edge belongs to the band above it."""
    return np.searchsorted(np.asarray(edges), np.asarray(scores), side="right") + 1


def equal_size_edges(scores, n_bands: int) -> list[int]:
    """Integer edges that split the scores into about ``n_bands`` bands of equal size."""
    quantiles = np.quantile(scores, np.arange(1, n_bands) / n_bands)
    return sorted({int(np.rint(q)) for q in quantiles})


def neighbour_p_values(n, defaults) -> np.ndarray:
    """Two-sided p-value of the difference in default rate between each band and the next."""
    n, defaults = np.asarray(n), np.asarray(defaults)
    return np.array(
        [proportions_ztest(defaults[i : i + 2], n[i : i + 2])[1] for i in range(len(n) - 1)]
    )


def make_bands(scores, y, n_initial: int, min_share: float, max_p: float) -> list[int]:
    """Edges of score bands whose default rate falls from one band to the next.

    Fixed rule: start from ``n_initial`` bands of about equal size (integer edges); merge the first
    pair of neighbours whose default rate does not fall, and repeat; then merge any band with less
    than ``min_share`` of the accounts with the neighbour of closest default rate; finally merge
    the neighbours that are hardest to tell apart while their p-value is above ``max_p``. The
    order is therefore true by construction on the data used here, and the p-values, computed on
    the data that chose the bands, are optimistic.
    """
    scores, y = np.asarray(scores), np.asarray(y)
    edges = equal_size_edges(scores, n_initial)
    while edges:
        band = assign_band(scores, edges)
        n = np.array([(band == b).sum() for b in range(1, len(edges) + 2)])
        if (n == 0).any():  # only possible with heavily tied scores
            edges.pop(min(int(np.argmin(n)), len(edges) - 1))
            continue
        rate = np.array([y[band == b].mean() for b in range(1, len(edges) + 2)])
        not_falling = np.flatnonzero(np.diff(rate) >= 0)
        if len(not_falling):
            edges.pop(int(not_falling[0]))
            continue
        small = np.flatnonzero(n < min_share * len(scores))
        if len(small):
            i = int(small[0])
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(n)]
            closest = min(neighbours, key=lambda j: abs(rate[j] - rate[i]))
            edges.pop(min(i, closest))
            continue
        p_values = neighbour_p_values(n, rate * n)
        if p_values.max() <= max_p:
            break
        edges.pop(int(p_values.argmax()))
    return edges


def band_table(scores, y, edges: list[int], scaling: Scaling) -> pd.DataFrame:
    """Volume, mean PD implied by the score, and observed default rate (95% Wilson) per band."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    band = assign_band(scores, edges)
    rows = []
    for b in range(1, len(edges) + 2):
        inside = band == b
        n, defaults = int(inside.sum()), int(y[inside].sum())
        low, high = proportion_confint(defaults, n, method="wilson") if n else (None, None)
        rows.append(
            {
                "band": b,
                "score_from": edges[b - 2] if b > 1 else None,
                "score_below": edges[b - 1] if b <= len(edges) else None,
                "n": n,
                "share": n / len(scores),
                "defaults": defaults,
                "mean_pd": float(scaling.pd_from_score(scores[inside]).mean()) if n else None,
                "default_rate": defaults / n if n else None,
                "default_rate_low": low,
                "default_rate_high": high,
            }
        )
    return pd.DataFrame(rows)


def rates_fall(table: pd.DataFrame) -> bool:
    """True if the observed default rate falls from every band to the next safer one.

    An empty band has no default rate, so the order cannot be confirmed: the answer is False.
    """
    return bool((np.diff(table["default_rate"].astype(float)) < 0).all())


# --- artifacts ----------------------------------------------------------------------------------


def save_scorecard(
    table: pd.DataFrame, scaling: Scaling, edges: list[int], folder: Path = ARTIFACTS_DIR
) -> None:
    """Write the points table (CSV) and the scale and band edges (JSON)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / POINTS_FILE, index=False, lineterminator="\n")
    meta = {"scaling": asdict(scaling), "band_edges": edges}
    (folder / META_FILE).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def card_identity(table: pd.DataFrame, scaling: Scaling, edges: list[int]) -> dict:
    """Everything that determines a client's score, PD and band, as a JSON-friendly dict.

    Open bin limits (infinite) and the limits of the missing bin are written as None.
    """
    rows = table[["feature", "lower", "upper", "is_missing", "points_exact", "points"]]
    rows = rows.replace([np.inf, -np.inf], np.nan).astype(object)
    return {
        "scaling": asdict(scaling),
        "band_edges": [int(e) for e in edges],
        "bins": rows.where(rows.notna(), None).to_dict(orient="records"),
    }


def same_card(card: dict, other: dict) -> bool:
    """True if two ``card_identity`` dicts are the same scorecard.

    Bin limits and exact points are compared to a relative 1e-6, so that rebuilding the card on
    another platform is not taken for a different card.
    """
    if card["scaling"] != other["scaling"] or card["band_edges"] != other["band_edges"]:
        return False
    if len(card["bins"]) != len(other["bins"]):
        return False
    for a, b in zip(card["bins"], other["bins"], strict=True):
        if any(a[k] != b[k] for k in ("feature", "is_missing", "points")):
            return False
        for k in ("lower", "upper", "points_exact"):
            if (a[k] is None) != (b[k] is None):
                return False
            if a[k] is not None and not np.isclose(a[k], b[k], rtol=1e-6, atol=0):
                return False
    return True


def load_scorecard(folder: Path = ARTIFACTS_DIR) -> tuple[pd.DataFrame, Scaling, list[int]]:
    """Read back the points table, the scale and the band edges."""
    folder = Path(folder)
    # Python's float() reads back exactly the number that was written.
    exact = dict.fromkeys(
        ["lower", "upper", "default_rate_train", "woe", "points_exact"],
        lambda text: float(text) if text else np.nan,
    )
    table = pd.read_csv(folder / POINTS_FILE, converters=exact)
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    return table, Scaling(**meta["scaling"]), meta["band_edges"]
