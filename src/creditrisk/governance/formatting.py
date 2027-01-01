"""Number formats shared by the documents generated from the saved metrics."""

from __future__ import annotations


def pct(value: float) -> str:
    """0.2212 -> "22.1%"."""
    return f"{100 * value:.1f}%"


def pct_interval(value: float, low: float, high: float) -> str:
    """Percentage with its 95% interval, e.g. "46.7% (45.4% a 48.0%)"."""
    return f"{pct(value)} ({pct(low)} a {pct(high)})"


def share(value: float) -> str:
    """0.2 -> "20%", for round shares such as a contact capacity."""
    return f"{100 * value:.0f}%"


def interval(m: dict) -> str:
    """Estimate with its 95% interval, e.g. "0.744 (0.728 a 0.759)"."""
    return f"{m['estimate']:.3f} ({m['low']:.3f} a {m['high']:.3f})"
