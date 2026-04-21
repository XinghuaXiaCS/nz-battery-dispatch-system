from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nz_battery_dispatch.policy.constraints import clip_power_to_constraints, next_soc
from nz_battery_dispatch.policy.explain import build_reason_codes
from nz_battery_dispatch.policy.fallback import threshold_fallback


@dataclass
class PolicyState:
    soc: float
    realised_pnl: float = 0.0
    equivalent_cycles: float = 0.0
    last_action: str = "hold"
    previous_signed_mw: float = 0.0


class DynamicRiskManager:
    @staticmethod
    def choose(interval_width: float, current_price: float, price_spike_threshold: float, soc: float) -> str:
        if current_price >= price_spike_threshold or interval_width >= 45:
            return "defensive"
        if interval_width >= 25 or soc <= 0.15:
            return "conservative"
        return "balanced"


class DispatchPolicyEngine:
    def __init__(self, battery_cfg: dict, policy_cfg: dict):
        self.battery_cfg = battery_cfg
        self.policy_cfg = policy_cfg

    def _confidence(self, p10: float, p50: float, p90: float) -> float:
        width = max(1.0, p90 - p10)
        scale = max(10.0, abs(p50))
        confidence = 1.0 - min(0.9, width / (scale + width))
        return float(np.clip(confidence, 0.05, 0.95))

    def decide(self, row: pd.Series, state: PolicyState) -> dict:
        p10 = float(row["pred_p10"])
        p50 = float(row["pred_p50"])
        p90 = float(row["pred_p90"])
        current_price = float(row["price"])
        reserve_price = float(row["reserve_price"])
        interval_width = p90 - p10
        confidence = self._confidence(p10, p50, p90)
        risk_level = DynamicRiskManager.choose(
            interval_width=interval_width,
            current_price=current_price,
            price_spike_threshold=self.policy_cfg["price_spike_threshold"],
            soc=state.soc,
        )

        use_fallback = bool(
            confidence < self.policy_cfg["low_confidence_threshold"] or int(row.get("latency_flag", 0)) == 1
        )

        if use_fallback:
            fb = threshold_fallback(row, {"soc": state.soc}, self.policy_cfg)
            action = fb["action"]
            energy_mw = fb["energy_mw"]
            reserve_mw = fb["reserve_mw"]
            reason_codes = fb["reason_codes"]
        else:
            reserve_signal = reserve_price >= self.policy_cfg["reserve_price_threshold"]
            reserve_share = self.battery_cfg["reserve_share_cap"] if reserve_signal else 0.0
            reserve_mw = self.battery_cfg["power_mw"] * reserve_share

            effective_power = self.battery_cfg["power_mw"] - reserve_mw
            # All score components below are in NZD per MWh so thresholds in
            # configs/base.yaml stay on a natural per-MWh scale.
            deg_cost_per_mwh = float(self.battery_cfg["degradation_cost_per_mwh"])
            # Operating penalty is $/action; amortise across MWh moved this step
            # so it lives on the same $/MWh scale as the spread and degradation.
            op_penalty_per_mwh = (
                float(self.battery_cfg["operating_penalty_per_action"]) / max(effective_power, 1e-6)
            )

            future_upside = (p50 - current_price) + 0.5 * (p90 - current_price)
            current_value = (current_price - p50) + 0.5 * (current_price - p10)
            charge_score = future_upside - deg_cost_per_mwh - op_penalty_per_mwh
            discharge_score = current_value - deg_cost_per_mwh - op_penalty_per_mwh

            if risk_level == "defensive":
                discharge_score -= 8.0
                charge_score -= 4.0
            elif risk_level == "conservative":
                discharge_score -= 4.0
                charge_score -= 2.0

            charge_thr = self.policy_cfg["spread_to_charge_threshold"]
            discharge_thr = self.policy_cfg["spread_to_discharge_threshold"]
            can_charge = (
                charge_score >= charge_thr and state.soc < self.battery_cfg["max_soc"] - 0.05
            )
            can_discharge = (
                discharge_score >= discharge_thr and state.soc > self.battery_cfg["min_soc"] + 0.05
            )

            # Size actions to fit within SoC headroom so we don't repeatedly
            # trigger the guardrail. Assumes 1-hour step (energy_mw ≡ MWh).
            capacity = float(self.battery_cfg["capacity_mwh"])
            charge_eff = float(self.battery_cfg["charge_efficiency"])
            discharge_eff = float(self.battery_cfg["discharge_efficiency"])
            charge_headroom_mwh = max(
                0.0, (self.battery_cfg["max_soc"] - state.soc) * capacity / charge_eff
            )
            discharge_headroom_mwh = max(
                0.0, (state.soc - self.battery_cfg["min_soc"]) * capacity * discharge_eff
            )
            base_energy = effective_power * 0.7
            charge_size = min(base_energy, charge_headroom_mwh)
            discharge_size = min(base_energy, discharge_headroom_mwh)

            # If both actions clear their thresholds, pick the one with the
            # higher score margin rather than relying on evaluation order.
            if can_charge and can_discharge:
                charge_margin = charge_score - charge_thr
                discharge_margin = discharge_score - discharge_thr
                if discharge_margin >= charge_margin:
                    action, energy_mw = "discharge", discharge_size
                else:
                    action, energy_mw = "charge", charge_size
            elif can_discharge:
                action, energy_mw = "discharge", discharge_size
            elif can_charge:
                action, energy_mw = "charge", charge_size
            else:
                action, energy_mw = "hold", 0.0

            reason_codes = build_reason_codes(
                action=action,
                current_price=current_price,
                p10=p10,
                p50=p50,
                p90=p90,
                soc=state.soc,
                reserve_price=reserve_price,
                uncertainty_threshold=self.policy_cfg["high_uncertainty_spread"],
                reserve_threshold=self.policy_cfg["reserve_price_threshold"],
            )

        signed_energy = 0.0
        if action == "charge":
            signed_energy = abs(energy_mw)
        elif action == "discharge":
            signed_energy = -abs(energy_mw)

        clipped = clip_power_to_constraints(
            requested_mw=signed_energy,
            power_mw=self.battery_cfg["power_mw"],
            transmission_limit_mw=float(row["transmission_limit_mw"]),
            availability_factor=float(row["availability_factor"]),
            previous_mw=state.previous_signed_mw,
            max_ramp_mw=self.battery_cfg.get("max_ramp_mw"),
        )
        new_soc = next_soc(
            current_soc=state.soc,
            energy_mwh=clipped,
            capacity_mwh=self.battery_cfg["capacity_mwh"],
            charge_eff=self.battery_cfg["charge_efficiency"],
            discharge_eff=self.battery_cfg["discharge_efficiency"],
        )

        if new_soc < self.battery_cfg["min_soc"] or new_soc > self.battery_cfg["max_soc"]:
            clipped = 0.0
            action = "hold"
            new_soc = state.soc
            reason_codes.append("SOC_GUARDRAIL_OVERRIDE")

        reserve_mw = min(
            reserve_mw,
            max(0.0, self.battery_cfg["power_mw"] - abs(clipped)),
        )

        return {
            "action": action,
            "energy_mw": round(abs(clipped), 4),
            "signed_energy_mw": round(clipped, 4),
            "reserve_mw": round(reserve_mw, 4),
            "confidence": round(confidence, 4),
            "risk_level": risk_level,
            "fallback_used": use_fallback,
            "reason_codes": reason_codes,
            "next_soc": round(new_soc, 4),
        }
