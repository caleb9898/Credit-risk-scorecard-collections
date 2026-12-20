"""Roll rates: month-to-month transitions between delinquency buckets (ADR-008, ADR-017).

The ``PAY_*`` codes are mapped to buckets with a mapping from ``config/assumptions.yaml``; what the
codes mean is an ASSUMPTION. Month k is ``PAY_k`` (1 = September ... 6 = April), so the transition
"month k" goes from ``PAY_{k+1}`` to ``PAY_k``: month 5 is April -> May and month 1 is August ->
September.

Uncertainty comes from a bootstrap that resamples accounts, not account-months: the months of one
account are not independent, and resampling whole accounts keeps them together.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from creditrisk.config import load_config


def load_buckets(name: str = "main") -> tuple[dict[int, str], list[str]]:
    """Code-to-bucket mapping and ordered bucket names of the configured mapping ``name``."""
    config = load_config("assumptions")["collections"]["buckets"][name]
    return {int(code): state for code, state in config["codes"].items()}, list(config["states"])


def to_bucket(codes: pd.Series, mapping: dict[int, str]) -> pd.Series:
    """Bucket of every ``PAY_*`` code. A code that the mapping does not cover is an error."""
    unknown = sorted(set(codes.unique()) - set(mapping))
    if unknown:
        raise ValueError(f"PAY codes without a bucket: {unknown}")
    return codes.map(mapping)


def account_counts(
    data: pd.DataFrame, months: list[int], mapping: dict[int, str], states: list[str]
) -> np.ndarray:
    """Transitions of every account in the given months, shape (accounts, from state, to state).

    Each month adds one transition per account, from ``PAY_{k+1}`` to ``PAY_k``.
    """
    position = {state: i for i, state in enumerate(states)}
    counts = np.zeros((len(data), len(states), len(states)))
    rows = np.arange(len(data))
    for k in months:
        start = to_bucket(data[f"PAY_{k + 1}"], mapping).map(position).to_numpy()
        end = to_bucket(data[f"PAY_{k}"], mapping).map(position).to_numpy()
        np.add.at(counts, (rows, start, end), 1)
    return counts


def matrix(counts: np.ndarray) -> np.ndarray:
    """Row shares of a transition count matrix (NaN for a state that nobody starts in)."""
    counts = np.asarray(counts, dtype=float)
    totals = counts.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, counts / totals, np.nan)


def rates(counts: np.ndarray, states: list[str], late_states: list[str]) -> pd.DataFrame:
    """Share of every starting state that worsens and that ends in a current (not late) state.

    Severity is 0 for the current states and 1, 2, ... for the late states in the given order.
    "Worsen" is moving to a late state more severe than the start; "to current" is the cure rate
    for a late state and the share that stays current for a current one.
    """
    counts = np.asarray(counts, dtype=float)
    level = np.array([late_states.index(s) + 1 if s in late_states else 0 for s in states])
    n = counts.sum(axis=1)
    worse = np.array([counts[i, level > level[i]].sum() for i in range(len(states))])
    current = counts[:, level == 0].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame(
            {"state": states, "n": n, "worsen": worse / n, "to_current": current / n}
        )


def bootstrap_sums(per_account: np.ndarray, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Sums over accounts of ``per_account`` in ``n_boot`` resamples of the accounts.

    ``per_account`` has one row per account (any trailing shape). The same seed gives the same
    resamples for any input with the same number of accounts, so different statistics computed
    from the same seed are paired.
    """
    per_account = np.asarray(per_account, dtype=float)
    n = len(per_account)
    flat = per_account.reshape(n, -1)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, flat.shape[1]))
    for b in range(n_boot):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        draws[b] = weights @ flat
    return draws.reshape(n_boot, *per_account.shape[1:])


def interval(draws: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval over the first axis of the bootstrap draws (NaN draws are ignored)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a state with no account gives NaN
        lower, upper = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return lower, upper


def default_rates(
    bucket: pd.Series, y: pd.Series, states: list[str], n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Default rate of every bucket with a 95% bootstrap interval (NaN for an empty bucket)."""
    one_hot = np.stack([(bucket == s).to_numpy() for s in states], axis=1).astype(float)
    per_account = np.stack([one_hot, one_hot * np.asarray(y)[:, None]], axis=-1)
    draws = bootstrap_sums(per_account, n_boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        lower, upper = interval(draws[..., 1] / draws[..., 0])
        n, defaults = per_account.sum(axis=0).T
        return pd.DataFrame(
            {
                "state": states,
                "n": n.astype(int),
                "defaults": defaults.astype(int),
                "rate": defaults / n,
                "lower": lower,
                "upper": upper,
            }
        )
