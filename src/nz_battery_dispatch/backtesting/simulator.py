from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nz_battery_dispatch.policy.policy_engine import DispatchPolicyEngine, PolicyState


def _annualised_return_to_vol(values: list[float]) -> float:
    """Annualised mean-to-volatility ratio of hourly P&L.

    NB: this is *not* a Sharpe ratio in the financial sense because hourly
    returns here are in $ (not % of capital) and no risk-free rate is subtracted.
    It is useful as a relative comparison across strategies on the same asset.
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2 or float(arr.std(ddof=1)) == 0:
        return 0.0
    return float(arr.mean() / arr.std(ddof=1) * sqrt(24 * 365))


def run_backtest(scored_df: pd.DataFrame, config: dict, policy: Any | None = None) -> tuple[pd.DataFrame, dict]:
    """Run a backtest.

    Parameters
    ----------
    scored_df : dataframe with ``price`` and ``pred_p10/50/90`` columns.
    config    : full config dict (battery + policy sections used here).
    policy    : optional pre-built policy implementing ``decide(row, state)``.
                Defaults to the rule-based ``DispatchPolicyEngine``.
    """
    battery = config["battery"]
    if policy is None:
        policy = DispatchPolicyEngine(battery_cfg=battery, policy_cfg=config["policy"])
    state = PolicyState(soc=battery["initial_soc"])

    results: list[dict] = []
    hourly_returns: list[float] = []
    guardrail_violations = 0

    for _, row in scored_df.sort_values("timestamp").iterrows():
        decision = policy.decide(row, state)
        signed_energy = float(decision["signed_energy_mw"])
        price = float(row["price"])
        reserve_capacity_factor = float(battery.get("reserve_capacity_factor", 0.05))
        reserve_revenue = float(decision["reserve_mw"]) * float(row["reserve_price"]) * reserve_capacity_factor

        # Convention: signed_energy is GRID-SIDE MWh (consistent with next_soc).
        # - Charge: we buy signed_energy MWh from the grid at `price`.
        #   Only signed_energy * charge_eff ends up stored in the battery.
        # - Discharge: we sell |signed_energy| MWh to the grid at `price`.
        #   The battery must give up |signed_energy| / discharge_eff internally.
        if signed_energy > 0:
            arbitrage_revenue = -price * signed_energy
        elif signed_energy < 0:
            arbitrage_revenue = price * abs(signed_energy)
        else:
            arbitrage_revenue = 0.0

        deg_cost = max(0.0, abs(signed_energy)) * float(battery["degradation_cost_per_mwh"])
        op_penalty = battery["operating_penalty_per_action"] if decision["action"] != "hold" else 0.0
        net_revenue = arbitrage_revenue + reserve_revenue - deg_cost - op_penalty

        state.realised_pnl += net_revenue
        state.equivalent_cycles += abs(signed_energy) / (2 * battery["capacity_mwh"])
        state.soc = decision["next_soc"]
        state.last_action = decision["action"]
        state.previous_signed_mw = signed_energy
        hourly_returns.append(net_revenue)

        if "SOC_GUARDRAIL_OVERRIDE" in decision["reason_codes"]:
            guardrail_violations += 1

        rec = {
            "timestamp": row["timestamp"],
            "region": row["region"],
            "price": price,
            "pred_p10": row["pred_p10"],
            "pred_p50": row["pred_p50"],
            "pred_p90": row["pred_p90"],
            "action": decision["action"],
            "signed_energy_mw": signed_energy,
            "energy_mw": decision["energy_mw"],
            "reserve_mw": decision["reserve_mw"],
            "confidence": decision["confidence"],
            "risk_level": decision["risk_level"],
            "fallback_used": decision["fallback_used"],
            "reason_codes": "|".join(decision["reason_codes"]),
            "soc": state.soc,
            "arbitrage_revenue": arbitrage_revenue,
            "reserve_revenue": reserve_revenue,
            "degradation_cost": deg_cost,
            "operating_penalty": op_penalty,
            "net_revenue": net_revenue,
        }
        results.append(rec)

    out_df = pd.DataFrame(results)
    metrics = {
        "realised_pnl": float(out_df["net_revenue"].sum()),
        "arbitrage_revenue": float(out_df["arbitrage_revenue"].sum()),
        "reserve_revenue": float(out_df["reserve_revenue"].sum()),
        "degradation_cost": float(out_df["degradation_cost"].sum()),
        "average_confidence": float(out_df["confidence"].mean()),
        "equivalent_cycles": float(state.equivalent_cycles),
        "guardrail_violations": int(guardrail_violations),
        "fallback_rate": float(out_df["fallback_used"].mean()),
        "pnl_vol_ratio_annualised": _annualised_return_to_vol(hourly_returns),
        "action_share_charge": float((out_df["action"] == "charge").mean()),
        "action_share_hold": float((out_df["action"] == "hold").mean()),
        "action_share_discharge": float((out_df["action"] == "discharge").mean()),
    }
    return out_df, metrics


def save_backtest_outputs(out_df: pd.DataFrame, metrics: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_dir / "backtest_results.csv", index=False)
    pd.DataFrame([metrics]).to_json(output_dir / "backtest_metrics.json", orient="records", indent=2)
