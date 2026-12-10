"""SIMULATION: what contacting the top accounts could be worth, under assumed effects.

Nothing here is observed. The data has no treatment records, and the observed transitions already
include whatever the bank did. The effect of a contact is an ASSUMPTION (``uplift``): the share of
the contacted accounts that would default in October and that the contact keeps out of default. It
is the same for every account and has no effect on the others. A prevented default saves
EAD x LGD, both ASSUMPTIONS (ADR-004, ADR-015).

No cost per contact is assumed: the result is the break-even cost, the cost per contact at which
the avoided loss pays for the contacts.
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
