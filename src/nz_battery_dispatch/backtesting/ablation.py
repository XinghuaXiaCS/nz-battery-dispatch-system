"""Business-facing ablation study.

Compares the full system against targeted variants to quantify the marginal
contribution of each design choice. Each variant is a minimal, localised
override of either the config or the scored forecast dataframe, so the rest
of the pipeline (backtester, reward function, constraints) stays unchanged.

Variants
--------
full                    The baseline recommended system.
no_degradation          deg_cost_per_mwh = 0 (in reward AND in scoring).
no_reserve              reserve_share_cap = 0 (no reserve revenue stacking).
point_forecast          p10 = p50 = p90 (collapses uncertainty to the median).
static_risk             risk_level frozen to "balanced" regardless of
                        volatility or SoC state.
no_fallback             disables the threshold fallback; low confidence still
                        flows through the scored decision logic.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import pandas as pd

from nz_battery_dispatch.backtesting.simulator import run_backtest
from nz_battery_dispatch.policy import policy_engine as _pe


def _cfg_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)


def _zero_degradation(cfg: dict) -> dict:
    c = _cfg_copy(cfg)
    c["battery"]["degradation_cost_per_mwh"] = 0.0
    return c


def _no_reserve(cfg: dict) -> dict:
    c = _cfg_copy(cfg)
    c["battery"]["reserve_share_cap"] = 0.0
    # Raise threshold so reserve signal is never active.
    c["policy"]["reserve_price_threshold"] = 1e9
    return c


def _no_fallback(cfg: dict) -> dict:
    c = _cfg_copy(cfg)
    c["policy"]["low_confidence_threshold"] = 0.0  # never triggers
    return c


def _collapse_to_point(scored_df: pd.DataFrame) -> pd.DataFrame:
    out = scored_df.copy()
    out["pred_p10"] = out["pred_p50"]
    out["pred_p90"] = out["pred_p50"]
    out["interval_width"] = 0.0
    return out


def _freeze_risk(cfg: dict) -> dict:
    """Monkey-patch the DynamicRiskManager to always return 'balanced'."""
    c = _cfg_copy(cfg)
    c["_freeze_risk"] = True
    return c


Variant = tuple[str, Callable[[dict, pd.DataFrame], tuple[dict, pd.DataFrame]]]


def _variant_full(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _cfg_copy(cfg), df.copy()


def _variant_no_deg(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _zero_degradation(cfg), df.copy()


def _variant_no_reserve(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _no_reserve(cfg), df.copy()


def _variant_point(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _cfg_copy(cfg), _collapse_to_point(df)


def _variant_static_risk(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _freeze_risk(cfg), df.copy()


def _variant_no_fallback(cfg: dict, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    return _no_fallback(cfg), df.copy()


VARIANTS: list[Variant] = [
    ("full", _variant_full),
    ("no_degradation", _variant_no_deg),
    ("no_reserve", _variant_no_reserve),
    ("point_forecast", _variant_point),
    ("static_risk", _variant_static_risk),
    ("no_fallback", _variant_no_fallback),
]


def _patched_backtest(variant_cfg: dict, variant_df: pd.DataFrame) -> dict:
    """Run backtest with optional monkey-patched risk manager."""
    if variant_cfg.pop("_freeze_risk", False):
        original = _pe.DynamicRiskManager.choose

        @staticmethod  # type: ignore[misc]
        def _frozen(*_args: Any, **_kwargs: Any) -> str:
            return "balanced"

        _pe.DynamicRiskManager.choose = _frozen  # type: ignore[assignment]
        try:
            _, metrics = run_backtest(variant_df, variant_cfg)
        finally:
            _pe.DynamicRiskManager.choose = original  # type: ignore[assignment]
    else:
        _, metrics = run_backtest(variant_df, variant_cfg)
    return metrics


def run_ablation(cfg: dict, scored_df: pd.DataFrame) -> pd.DataFrame:
    """Run all variants and return a tidy comparison table."""
    rows = []
    for name, builder in VARIANTS:
        variant_cfg, variant_df = builder(cfg, scored_df)
        metrics = _patched_backtest(variant_cfg, variant_df)
        rows.append(
            {
                "variant": name,
                "realised_pnl": round(metrics["realised_pnl"], 2),
                "arbitrage_revenue": round(metrics["arbitrage_revenue"], 2),
                "reserve_revenue": round(metrics["reserve_revenue"], 2),
                "degradation_cost": round(metrics["degradation_cost"], 2),
                "equivalent_cycles": round(metrics["equivalent_cycles"], 2),
                "pnl_vol_ratio_annualised": round(metrics["pnl_vol_ratio_annualised"], 3),
                "guardrail_violations": metrics["guardrail_violations"],
                "fallback_rate": round(metrics["fallback_rate"], 3),
                "action_share_charge": round(metrics["action_share_charge"], 3),
                "action_share_hold": round(metrics["action_share_hold"], 3),
                "action_share_discharge": round(metrics["action_share_discharge"], 3),
            }
        )
    return pd.DataFrame(rows)
