from __future__ import annotations


def should_promote_challenger(champion_metrics: dict, challenger_metrics: dict, rules: dict) -> bool:
    """Return True iff the challenger beats the champion on both forecast MAE
    and the annualised P&L/volatility ratio by the required margins."""
    champion_mae = champion_metrics["forecast"]["mae"]
    challenger_mae = challenger_metrics["forecast"]["mae"]
    ratio_key = "pnl_vol_ratio_annualised"
    champion_ratio = champion_metrics["policy"].get(ratio_key, 0.0)
    challenger_ratio = challenger_metrics["policy"].get(ratio_key, 0.0)

    mae_improvement = (champion_mae - challenger_mae) / max(1e-9, champion_mae)
    denom = abs(champion_ratio) if champion_ratio != 0 else 1.0
    ratio_improvement = (challenger_ratio - champion_ratio) / max(1e-9, denom)

    return (
        mae_improvement >= rules["required_mae_improvement_pct"]
        and ratio_improvement >= rules["required_sharpe_improvement_pct"]
    )
