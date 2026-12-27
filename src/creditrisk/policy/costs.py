"""Cut-off policy for a preventive action on existing accounts (ADR-020).

The accounts are cards already granted, so a cut-off here decides which accounts get a preventive
action (a credit-line freeze or an early contact), not which applicants are approved.

Conventions:
- PD in [0, 1]; an account is flagged when its PD is at or above the threshold (the same rule as
  ``creditrisk.validation.metrics.confusion_at_threshold``).
- Costs are per account, in units of one false alarm. ASSUMPTION: a false alarm (a flagged account
  that does not default) costs 1; ``ratio`` is the net benefit of acting on an account that would
  default, against not acting. It includes how well the action works, which is not observed, so any
  cost or saving is a SIMULATION: if the action has no effect the ratio is 0 and nothing is saved.
  Writing it as "a missed default costs ``ratio``, a correct decision costs 0" gives the same
  thresholds and the same absolute saving; ratios of costs (a relative saving) would depend on that
  choice and are not reported.
- ``el`` is the expected loss of every account and ``exposure`` its exposure at default; both depend
  on the assumed CCF (and the loss on the assumed LGD).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _finite(value: float) -> float | None:
    """The value, or None when it is NaN or infinite (an empty denominator; not valid JSON)."""
    return float(value) if np.isfinite(value) else None


def bayes_threshold(ratio: float) -> float:
    """Threshold that minimises the expected cost when the PD is calibrated: 1 / (1 + ratio).

    Flagging an account costs (1 - PD) in expectation and not flagging it costs ratio x PD, so it
    pays to flag when PD > 1 / (1 + ratio).
    """
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    return 1 / (1 + ratio)


def implied_ratio(threshold: float) -> float:
    """Cost ratio for which ``threshold`` is the theoretical threshold: 1 / threshold - 1.

    A cut-off set by capacity implicitly assumes this ratio, if the PD is calibrated.
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    return 1 / threshold - 1


def expected_cost(fp: int, fn: int, n: int, ratio: float) -> float:
    """Cost per account: (false alarms + ratio x missed defaults) / accounts."""
    return (fp + ratio * fn) / n


def tradeoff_curve(y, pd_hat, el=None, exposure=None) -> pd.DataFrame:
    """Operating-point rates at every distinct PD used as threshold.

    The first row flags no account (threshold infinity); the last flags all of them. Accounts tied
    at a PD are flagged together. Columns ``share_el`` and ``share_defaulted_exposure`` are added
    when ``el`` and ``exposure`` are given.
    """
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    n, n_defaults = y.size, int(y.sum())

    last_of_tie = np.r_[p[1:] != p[:-1], True]
    tp = np.r_[0, np.cumsum(y == 1)[last_of_tie]]
    fp = np.r_[0, np.cumsum(y == 0)[last_of_tie]]
    flagged = tp + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        curve = pd.DataFrame(
            {
                "threshold": np.r_[np.inf, p[last_of_tie]],
                "n_flagged": flagged,
                "tp": tp,
                "fp": fp,
                "flag_rate": flagged / n,
                "recall": tp / n_defaults,
                "precision": np.where(flagged > 0, tp / flagged, np.nan),
                "false_positive_rate": fp / (n - n_defaults),
                "default_rate_unflagged": np.where(
                    flagged < n, (n_defaults - tp) / (n - flagged), np.nan
                ),
            }
        )
    if el is not None:
        el = np.asarray(el, dtype=float)[order]
        curve["share_el"] = np.r_[0, np.cumsum(el)[last_of_tie]] / el.sum()
    if exposure is not None:
        defaulted = np.asarray(exposure, dtype=float)[order] * y
        curve["share_defaulted_exposure"] = (
            np.r_[0, np.cumsum(defaulted)[last_of_tie]] / defaulted.sum()
        )
    return curve


def policy_point(
    y, pd_hat, threshold: float, el=None, exposure=None, ratio: float | None = None
) -> dict[str, float]:
    """Rates of the policy that flags ``PD >= threshold``, and its cost if ``ratio`` is given.

    Rates with an empty denominator (precision with no account flagged, default rate of the
    unflagged accounts with all of them flagged) are None.
    """
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    flag, default = p >= threshold, y == 1
    tp, fp = int(np.sum(flag & default)), int(np.sum(flag & ~default))
    n_flagged, n_defaults = tp + fp, int(default.sum())
    point = {
        "threshold": _finite(threshold),  # None: no account flagged
        "flag_rate": n_flagged / y.size,
        "recall": tp / n_defaults,
        "precision": tp / n_flagged if n_flagged else None,
        "false_positive_rate": fp / (y.size - n_defaults),
        "default_rate_unflagged": (
            (n_defaults - tp) / (y.size - n_flagged) if n_flagged < y.size else None
        ),
    }
    if el is not None:
        el = np.asarray(el, dtype=float)
        point["el_flagged"] = float(el[flag].sum())
        point["share_el"] = float(el[flag].sum() / el.sum())
    if exposure is not None:
        defaulted = np.asarray(exposure, dtype=float) * default
        point["share_defaulted_exposure"] = float(defaulted[flag].sum() / defaulted.sum())
    if ratio is not None:
        point["cost"] = expected_cost(fp, n_defaults - tp, y.size, ratio)
    return point


def _min_cost_row(curve: pd.DataFrame, n: int, ratio: float) -> pd.Series:
    n_defaults = curve["tp"].iloc[-1]
    cost = expected_cost(curve["fp"], n_defaults - curve["tp"], n, ratio)
    return curve.iloc[int(np.argmin(cost.to_numpy()))]  # ties: the fewest accounts flagged


def min_cost_point(y, pd_hat, ratio: float, el=None, exposure=None) -> dict[str, float]:
    """The policy point with the lowest observed cost per account over all thresholds."""
    row = _min_cost_row(tradeoff_curve(y, pd_hat), len(y), ratio)
    return policy_point(y, pd_hat, row["threshold"], el=el, exposure=exposure, ratio=ratio)


def recall_threshold(y, pd_hat, target: float) -> float:
    """Highest threshold whose recall reaches ``target`` (a share of the defaults, in (0, 1])."""
    if not 0 < target <= 1:
        raise ValueError("target must be in (0, 1]")
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    default_pds = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * default_pds.size - 1e-9))
    return float(default_pds[k - 1])


def bootstrap_point(
    y,
    pd_hat,
    threshold: float,
    el=None,
    exposure=None,
    ratio: float | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """``policy_point`` with 95% bootstrap intervals (``_low``, ``_high``) at a fixed threshold.

    The bootstrap resamples accounts and keeps the PDs and the threshold fixed.
    """
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    el = None if el is None else np.asarray(el, dtype=float)
    exposure = None if exposure is None else np.asarray(exposure, dtype=float)
    point = policy_point(y, p, threshold, el, exposure, ratio)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, y.size, y.size)
        draws.append(
            policy_point(
                y[rows],
                p[rows],
                threshold,
                None if el is None else el[rows],
                None if exposure is None else exposure[rows],
                ratio,
            )
        )
    draws = pd.DataFrame(draws)
    out = dict(point)
    for name in point:
        if name == "threshold":
            continue
        values = pd.to_numeric(draws[name], errors="coerce").dropna()
        low, high = np.quantile(values, [0.025, 0.975]) if len(values) else (np.nan, np.nan)
        out[f"{name}_low"], out[f"{name}_high"] = _finite(low), _finite(high)
    return out


def bootstrap_min_cost(y, pd_hat, ratio: float, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% bootstrap interval of the lowest-cost threshold and of the share it flags.

    The threshold is chosen again in every resample, so the interval shows how much the chosen
    point would move with another sample of accounts. A threshold limit is None when flagging no
    account is the cheapest policy in that tail.
    """
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    rng = np.random.default_rng(seed)
    thresholds, shares = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, y.size, y.size)
        row = _min_cost_row(tradeoff_curve(y[rows], p[rows]), y.size, ratio)
        thresholds[b], shares[b] = row["threshold"], row["flag_rate"]
    # No interpolation: a resample where flagging nobody is cheapest gives an infinite threshold.
    t_low, t_high = np.quantile(thresholds, [0.025, 0.975], method="inverted_cdf")
    s_low, s_high = np.quantile(shares, [0.025, 0.975])
    return {
        "threshold_low": _finite(t_low),
        "threshold_high": _finite(t_high),
        "flag_rate_low": float(s_low),
        "flag_rate_high": float(s_high),
    }


def paired_bootstrap(y, scores: dict, statistic, n_boot: int = 1000, seed: int = 0) -> dict:
    """Estimate and 95% bootstrap interval of every value that ``statistic(y, scores)`` returns.

    ``scores`` maps a model name to its PDs. Every replicate resamples the same accounts for all the
    models, so differences between models are paired. ``statistic`` returns a flat dict of floats;
    anything it chooses from the data (a threshold, the default rate) is chosen again in every
    replicate, so that choice is part of the interval.
    """
    y = np.asarray(y)
    scores = {name: np.asarray(s, dtype=float) for name, s in scores.items()}
    estimate = statistic(y, scores)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rows = rng.integers(0, y.size, y.size)
        draws.append(statistic(y[rows], {name: s[rows] for name, s in scores.items()}))
    draws = pd.DataFrame(draws)
    out = {}
    for name, value in estimate.items():
        low, high = np.quantile(draws[name], [0.025, 0.975])
        out[name] = {"estimate": float(value), "low": float(low), "high": float(high)}
    return out
