"""Phase 12 on training data: fairness audit of both PD models (ADR-019).

Every account has the out-of-fold PD (repeat 1) of both models, from
``creditrisk.loss.report.out_of_fold_pds``. The test set is not used.
"""

from __future__ import annotations

import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.fairness.audit import (
    flag_threshold,
    group_labels,
    group_table,
    holm,
    proxy_auc,
    rates,
)
from creditrisk.features.engineering import build_features
from creditrisk.models.evaluation import records
from creditrisk.models.gbm import load_frozen

MODELS = ("lightgbm", "logistic")


def fairness_report(train: pd.DataFrame, pds: pd.DataFrame, n_boot: int | None = None) -> dict:
    """Group tables at the main operating point, flag rates at every capacity, and proxy AUCs."""
    project = load_config("project")
    settings, seed = project["fairness"], project["seed"]
    n_boot = settings["n_boot"] if n_boot is None else n_boot
    groups = group_labels(train, settings["age_edges"])
    y = train[TARGET].to_numpy()

    models = {}
    for model in MODELS:
        p = pds[model].to_numpy()
        thresholds = {share: flag_threshold(p, share) for share in settings["flag_shares"]}
        main = thresholds[settings["main_flag_share"]]
        tables, by_capacity = {}, {}
        for attribute in groups.columns:
            table = group_table(y, p, groups[attribute], main, n_boot=n_boot, seed=seed)
            tables[attribute] = records(table)
            labels = groups[attribute].to_numpy()
            by_capacity[attribute] = [
                {
                    "flag_share": share,
                    "group": name,
                    **rates(y[labels == name], p[labels == name], t),
                }
                for share, t in thresholds.items()
                for name in sorted(pd.unique(labels))
            ]
        # One family per model: the calibration tests of all its groups, adjusted together.
        rows = [r for attribute in groups.columns for r in tables[attribute]]
        for row, adjusted in zip(rows, holm([r["calibration_p"] for r in rows]), strict=True):
            row["calibration_p_holm"] = adjusted
        models[model] = {
            "thresholds": {str(share): t for share, t in thresholds.items()},
            "overall": rates(y, p, main),
            "groups": tables,
            "by_capacity": by_capacity,
        }

    # Can the model inputs tell the groups apart? LightGBM's 20 inputs include the logistic's 5.
    inputs = list(load_frozen().specs)
    X = build_features(train)[inputs]
    proxy = {}
    for attribute in groups.columns:
        names = sorted(pd.unique(groups[attribute]))
        if len(names) == 2:
            names = names[:1]  # the two groups are complements: one check is enough
        proxy[attribute] = {
            name: proxy_auc(X, groups[attribute] == name, seed=seed) for name in names
        }
    # Ages by decade before the oldest bands were merged into the last one.
    decades = group_labels(train, [30, 40, 50, 60])["AGE_BAND"].value_counts().sort_index()
    return {
        "n_accounts": int(len(train)),
        "settings": settings,
        "n_boot": n_boot,
        "group_sizes": {a: groups[a].value_counts().sort_index().to_dict() for a in groups.columns},
        "age_decade_sizes": decades.to_dict(),
        "models": models,
        "proxy_auc": proxy,
        "proxy_features": inputs,
    }
