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
from creditrisk.monitoring.drift import (
    resample_mix,
    segment_masks,
    shift_outcomes_at_random,
    shift_outcomes_by_risk,
)
from creditrisk.monitoring.stability import (
    auc_interval,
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


def _scenario(name, kind, X, y, pds, rows, dev, settings) -> dict:
    """PSI, CSI, discrimination, calibration and triggers of one scenario sample.

    ``rows`` are positions in the training accounts (repeated for a resample); ``y`` are the
    scenario's outcomes for those rows. Calibration and the AUC interval treat the copies of an
    account as one account.
    """
    rules, n_boot, seed = settings["rules"], settings["n_boot"], settings["seed"]
    X_s = X.iloc[rows]
    out = {"scenario": name, "kind": kind, "n": int(len(rows))}
    csi = csi_table(X, X_s, list(X.columns))
    csi_max = float(csi["csi"].max())
    for model in MODELS:
        p = pds[model].to_numpy()
        calibration = calibration_check(y, p[rows], rules["calibration_z"], accounts=rows)
        point, lower, upper = auc_interval(y, p[rows], rows, n_boot=n_boot, seed=seed)
        psi_pd = stability_index(p, p[rows])
        out[model] = {
            "psi_pd": psi_pd,
            "auc": point,
            "auc_ci": [lower, upper],
            "mean_pd": float(p[rows].mean()),
            "default_rate": float(np.mean(y)),
            "calibration": calibration,
            "flags": monitoring_flags(psi_pd, csi_max, dev[model] - point, calibration, rules),
        }
    base_band, band = _bands(pds["lightgbm"]), _bands(pds["lightgbm"].iloc[rows])
    out["psi_band"] = stability_index(base_band, band)
    out["csi_top"] = records(csi.head(5))
    return out


def stability_report(train: pd.DataFrame, pds: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Month-to-month CSI and the declared drift scenarios with the monitoring triggers.

    ``n_boot`` is the number of bootstrap replicates of each scenario's AUC interval.
    """
    project = load_config("project")
    rules = project["monitoring"]
    scenarios = load_config("assumptions")["drift"]
    seed = project["seed"]
    settings = {"rules": rules, "n_boot": n_boot, "seed": seed}
    frozen = load_frozen()
    X = build_features(train)[list(frozen.specs)]
    y = train[TARGET]
    dev = {model: auc(y, pds[model]) for model in MODELS}
    masks = segment_masks(train)
    every = np.arange(len(train))

    def run(name, kind, outcomes, rows):
        return _scenario(name, kind, X, outcomes, pds, rows, dev, settings)

    rows = [run("development", "none", y.to_numpy(), every)]
    for i, (segment, multiplier) in enumerate(scenarios["mix"].items()):
        picked = resample_mix(masks[segment], multiplier, seed + i)
        result = run(f"mix_{segment}", "mix", y.to_numpy()[picked], picked)
        result["segment_share"] = {
            "before": float(masks[segment].mean()),
            "after": float(masks[segment].to_numpy()[picked].mean()),
        }
        rows.append(result)
    outcome = scenarios["outcome"]
    for j, m in enumerate(outcome["by_risk"]):
        shifted = shift_outcomes_by_risk(y, pds["lightgbm"], m, seed + 100 + j)
        result = run(f"by_risk_x{m}", "outcome_by_risk", shifted.to_numpy(), every)
        result["odds_multiplier"] = m
        rows.append(result)
    for k, (segment, multipliers) in enumerate(outcome["at_random"].items()):
        mask = pd.Series(True, index=train.index) if segment == "all_accounts" else masks[segment]
        for j, m in enumerate(multipliers):
            shifted = shift_outcomes_at_random(y, mask, m, seed + 200 + 10 * k + j)
            result = run(
                f"at_random_{segment}_x{m}", "outcome_at_random", shifted.to_numpy(), every
            )
            result["odds_multiplier"] = m
            result["segment_default_rate"] = {
                "before": float(y[mask].mean()),
                "after": float(shifted[mask].mean()),
            }
            rows.append(result)

    monthly = monthly_csi(train)
    limit = train["LIMIT_BAL"]
    return {
        "SIMULATION": "drift scenarios are declared, not observed (ADR-003)",
        "n_accounts": int(len(train)),
        "rules": rules,
        "scenario_settings": scenarios,
        "n_boot": n_boot,
        "development_auc": dev,
        "segment_shares": {name: float(mask.mean()) for name, mask in masks.items()},
        "low_limit_cut_off": {
            "limit": float(limit.quantile(0.2)),
            "share_at_cut_off": float((limit == limit.quantile(0.2)).mean()),
        },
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
    _, scaling, edges = load_scorecard()
    bands = list(range(1, len(edges) + 2))
    base_band = _bands(pds["lightgbm"])
    # PD at each band edge: band b runs from the PD of its upper edge to the PD of its lower one.
    edge_pd = [float(scaling.pd_from_score(e)) for e in edges]
    band_pd_range = [
        {
            "band": b,
            "pd_low": edge_pd[b - 1] if b <= len(edges) else 0.0,
            "pd_high": edge_pd[b - 2] if b >= 2 else 1.0,
        }
        for b in bands
    ]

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
        "band_pd_range": band_pd_range,
        "scenarios": scenarios,
    }
