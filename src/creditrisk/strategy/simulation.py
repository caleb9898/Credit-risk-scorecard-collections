"""SIMULATION: what contacting the top accounts could be worth, under assumed effects.

Nothing here is observed. The data has no treatment records, and the observed transitions already
include whatever the bank did. The effect of a contact is an ASSUMPTION (``uplift``): the share of
the contacted accounts that would default in October and that the contact keeps out of default. It
is the same for every account and has no effect on the others.

A prevented default is ASSUMED to save its whole loss, EAD x LGD (both ASSUMPTIONS, ADR-004,
ADR-015): the account does not default later. If a share r of the prevented defaults defaulted
later with the same loss, every benefit here would be multiplied by (1 - r), exactly as a smaller
``uplift`` would.

With the same effect for every account, ranking by PD is the best rule by construction: it picks
the accounts most likely to default. If some accounts respond less to a contact, another rule
could do better, and finding out would need treatment data.

No cost per contact is assumed: the result is the break-even cost, the cost per contact at which
the avoided loss pays for the contacts. It is an average over the whole campaign; the extra contacts
of a larger campaign are worth less (see ``incremental_break_even``).
"""

from __future__ import annotations

import numpy as np

from creditrisk.strategy.capture import expected_captured, n_contacts


def simulate(y, priority, ead, capacity: float, uplift: float, lgd: float) -> dict[str, float]:
    """Contacts, captured and prevented defaults, avoided loss and break-even cost at one capacity.

    Contacted accounts are the top ``capacity`` share by ``priority`` (ties in expectation, as in
    ``creditrisk.strategy.capture``). Amounts are in the units of ``ead``.
    """
    if not 0 < capacity <= 1:
        raise ValueError("capacity must be in (0, 1]")
    for name, value in (("uplift", uplift), ("lgd", lgd)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    y, ead = np.asarray(y, float), np.asarray(ead, float)
    n = int(n_contacts([capacity], len(y))[0])
    captured = float(expected_captured(y, priority, [n])[0])
    exposure = float(expected_captured(y * ead, priority, [n])[0])
    avoided = uplift * lgd * exposure
    return {
        "contacted": n,
        "captured_defaults": captured,
        "prevented_defaults": uplift * captured,
        "captured_exposure": exposure,
        "avoided_loss": avoided,
        "break_even_cost": avoided / n,
    }


def incremental_break_even(rows: list[dict]) -> list[float]:
    """Break-even cost of the extra contacts between consecutive capacities of one rule and effect.

    ``rows`` are ``simulate`` results sorted by capacity. The first value is the average break-even
    of the smallest campaign; each later one is the extra avoided loss over the extra contacts.
    """
    out, previous = [], {"avoided_loss": 0.0, "contacted": 0}
    for row in rows:
        extra = row["contacted"] - previous["contacted"]
        out.append((row["avoided_loss"] - previous["avoided_loss"]) / extra)
        previous = row
    return out
