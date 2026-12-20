"""Phase 11 on training data: month-to-month stability, drift scenarios and PD stress (ADR-018).

Everything uses the 24,000 training accounts with the out-of-fold PDs of both models (repeat 1,
``creditrisk.loss.report.out_of_fold_pds``). The test set is not used here; the train-against-test
sanity check is ``stability_on_test`` in the final-evaluation module.

Drift and stress results are SIMULATION: the data is one snapshot, so no out-of-time drift can be
observed (ADR-003).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.features.engineering import build_features
from creditrisk.loss.expected_loss import ead_proxy, expected_loss, loss_by_group
from creditrisk.models.evaluation import records
from creditrisk.models.gbm import load_frozen
from creditrisk.models.scorecard import assign_band, load_scorecard
from creditrisk.monitoring.drift import resample_mix, segment_masks, shift_outcomes
from creditrisk.monitoring.stability import (
    calibration_check,
    csi_table,
    monitoring_flags,
    monthly_csi,
    stability_index,
)
from creditrisk.monitoring.stress import band_migration, shift_to_mean
from creditrisk.validation.metrics import auc

MODELS = ("lightgbm", "logistic")


def _bands(pd_hat: pd.Series) -> np.ndarray:
    """Published score bands (ADR-014) of a PD, through the scorecard scale."""
    _, scaling, edges = load_scorecard()
    return assign_band(np.rint(scaling.score_from_pd(pd_hat)), edges)


def _scenario(name, kind, X, y, pds, rows, dev, rules, z) -> dict:
    """PSI, CSI, discrimination, calibration and triggers of one scenario sample.

    ``rows`` are positions in the training accounts (repeated for a resample); ``y`` are the
    scenario's outcomes for those rows.
    """
    X_s = X.iloc[rows]
    out = {"scenario": name, "kind": kind, "n": int(len(rows))}
    for model in MODELS:
        p = pds[model].to_numpy()
        calibration = calibration_check(y, p[rows], z)
        out[model] = {
            "psi_pd": stability_index(p, p[rows]),
            "auc": auc(y, p[rows]),
            "mean_pd": float(p[rows].mean()),
            "default_rate": float(np.mean(y)),
            "calibration": calibration,
        }
    base_band, band = _bands(pds["lightgbm"]), _bands(pds["lightgbm"].iloc[rows])
    out["psi_band"] = stability_index(base_band, band)
    csi = csi_table(X, X_s, list(X.columns))
    out["csi_top"] = records(csi.head(5))
    main = out["lightgbm"]
    out["flags"] = monitoring_flags(
        main["psi_pd"], float(csi["csi"].max()), dev - main["auc"], main["calibration"], rules
    )
    return out


def stability_report(train: pd.DataFrame, pds: pd.DataFrame) -> dict:
    """Month-to-month CSI and the declared drift scenarios with the monitoring triggers."""
    rules = load_config("project")["monitoring"]
    scenarios = load_config("assumptions")["drift"]
    seed = load_config("project")["seed"]
    z = rules["calibration_z"]
    frozen = load_frozen()
    X = build_features(train)[list(frozen.specs)]
    y = train[TARGET]
    dev = auc(y, pds["lightgbm"])
    masks = segment_masks(train)
    every = np.arange(len(train))

    rows = [_scenario("development", "none", X, y.to_numpy(), pds, every, dev, rules, z)]
    for i, (segment, multiplier) in enumerate(scenarios["mix"].items()):
        picked = resample_mix(masks[segment], multiplier, seed + i)
        result = _scenario(
            f"mix_{segment}", "mix", X, y.to_numpy()[picked], pds, picked, dev, rules, z
        )
        result["segment_share"] = {
            "before": float(masks[segment].mean()),
            "after": float(masks[segment].to_numpy()[picked].mean()),
        }
        rows.append(result)
    for segment, multipliers in scenarios["outcome"].items():
        mask = pd.Series(True, index=train.index) if segment == "all_accounts" else masks[segment]
        for j, m in enumerate(multipliers):
            shifted = shift_outcomes(y, mask, m, seed + 100 + j)
            result = _scenario(
                f"outcome_{segment}_x{m}",
                "outcome",
                X,
                shifted.to_numpy(),
                pds,
                every,
                dev,
                rules,
                z,
            )
            result["odds_multiplier"] = m
            result["segment_default_rate"] = {
                "before": float(y[mask].mean()),
                "after": float(shifted[mask].mean()),
            }
            rows.append(result)

    monthly = monthly_csi(train)
    return {
        "SIMULATION": "drift scenarios are declared, not observed (ADR-003)",
        "n_accounts": int(len(train)),
        "rules": rules,
        "scenario_settings": scenarios,
        "development_auc": {model: auc(y, pds[model]) for model in MODELS},
        "segment_shares": {name: float(mask.mean()) for name, mask in masks.items()},
        "monthly_csi": records(monthly),
        "monthly_csi_max": monthly.groupby("variable")["csi"].max().to_dict(),
        "scenarios": rows,
    }


def stress_report(train: pd.DataFrame, pds: pd.DataFrame) -> dict:
    """Expected loss and band migration when the mean PD is multiplied by each ASSUMED factor."""
    assumptions = load_config("assumptions")
    multipliers = assumptions["stress"]["default_rate_multiplier_grid"]
    adverse = assumptions["stress"]["adverse"]
    ccf, lgd = assumptions["ead"]["ccf_base"], assumptions["lgd"]["lgd_base"]
    bill, limit = train["BILL_AMT1"], train["LIMIT_BAL"]
    ead_ref, ead_adv = ead_proxy(bill, limit, ccf), ead_proxy(bill, limit, adverse["ccf"])
    _, _, edges = load_scorecard()
    bands = list(range(1, len(edges) + 2))
    base_band = _bands(pds["lightgbm"])

    scenarios = []
    for m in multipliers:
        row = {"multiplier": m}
        for model in MODELS:
            shifted, delta = shift_to_mean(pds[model], m * pds[model].mean())
            row[model] = {
                "log_odds_shift": delta,
                "mean_pd": float(shifted.mean()),
                "el_reference": float(expected_loss(shifted, ead_ref, lgd).sum()),
                "el_adverse": float(expected_loss(shifted, ead_adv, adverse["lgd"]).sum()),
            }
            if model == "lightgbm":
                band = _bands(shifted)
                by_band = loss_by_group(band, shifted, ead_ref, lgd).rename(
                    columns={"group": "band"}
                )
                row["bands"] = records(by_band)
                row["share_by_band"] = (
                    pd.Series(band)
                    .value_counts(normalize=True)
                    .reindex(bands, fill_value=0)
                    .tolist()
                )
                row["migration"] = band_migration(base_band, band, bands).to_numpy().tolist()
                row["share_moved_to_riskier_band"] = float(np.mean(band < base_band))
        scenarios.append(row)
    base = scenarios[0]
    for row in scenarios:
        for model in MODELS:
            for key in ("el_reference", "el_adverse"):
                row[model][f"{key}_vs_base"] = row[model][key] / base[model]["el_reference"]

    return {
        "ASSUMPTIONS": {
            "multipliers": multipliers,
            "ccf_reference": ccf,
            "lgd_reference": lgd,
            "adverse": adverse,
            "horizon": "default in one month (October 2005)",
            "currency": "NT dollars of 2005",
            "method": "one log-odds shift per scenario, set so the mean PD is multiplier x base",
        },
        "n_accounts": int(len(train)),
        "ead_reference": float(ead_ref.sum()),
        "ead_adverse": float(ead_adv.sum()),
        "bands": bands,
        "scenarios": scenarios,
    }
