from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nz_battery_dispatch.backtesting.ablation import run_ablation
from nz_battery_dispatch.backtesting.scenarios import scenario_summary
from nz_battery_dispatch.backtesting.simulator import run_backtest, save_backtest_outputs
from nz_battery_dispatch.data.sample_data import bootstrap_sample_data
from nz_battery_dispatch.data.warehouse import build_warehouse, read_feature_mart
from nz_battery_dispatch.forecasting.loader import load_forecaster
from nz_battery_dispatch.forecasting.train import temporal_split, train_forecast_model
from nz_battery_dispatch.monitoring.reporting import build_monitoring_report, save_monitoring_report
from nz_battery_dispatch.retraining.rolling import rolling_retrain
from nz_battery_dispatch.tracking import log_file, log_metrics, log_params_flat, start_run


def pipeline_bootstrap(config: dict) -> None:
    bootstrap_sample_data(
        raw_dir=config["paths"]["raw_dir"],
        start=config["data"]["start_date"],
        end=config["data"]["end_date"],
        regions=config["data"]["regions"],
        seed=config["project"]["seed"],
    )


def pipeline_ingest_emi(config: dict, months_back: int = 3) -> dict[str, Path]:
    """Ingest real EMI + NASA POWER data into raw/, with synthetic fallback."""
    from nz_battery_dispatch.data.emi import ingest_emi_cli

    return ingest_emi_cli(config, months_back=months_back)


def pipeline_build_warehouse(config: dict) -> None:
    build_warehouse(config)


def pipeline_train_forecast(config: dict) -> tuple[str, dict]:
    df = read_feature_mart(config["paths"]["warehouse_path"], config["data"]["default_region"])
    return train_forecast_model(config, df)


def pipeline_backtest(config: dict) -> tuple[dict, dict]:
    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    _, _, test_df = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )

    model = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    target_col = "target_price_t_plus_1"
    scored_test = model.predict(test_df.dropna(subset=config["forecast"]["features"] + [target_col]))
    scored_test = scored_test.dropna(subset=["pred_p50"])
    out_df, metrics = run_backtest(scored_test, config)
    save_backtest_outputs(out_df, metrics, config["paths"]["output_dir"])
    scenarios = scenario_summary(out_df, scored_test)
    with open(Path(config["paths"]["output_dir"]) / "scenario_summary.json", "w", encoding="utf-8") as f:
        json.dump(scenarios, f, indent=2)

    with start_run(
        experiment="nz-battery-dispatch-backtest",
        run_name=f"{region}_{backend}",
        tags={"backend": backend, "region": region},
    ):
        log_params_flat(config["battery"], prefix="battery")
        log_params_flat(config["policy"], prefix="policy")
        log_metrics(metrics)
        log_file(str(Path(config["paths"]["output_dir"]) / "backtest_metrics.json"))
        log_file(str(Path(config["paths"]["output_dir"]) / "scenario_summary.json"))
    return metrics, scenarios


def pipeline_monitor(config: dict) -> dict:
    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    train_df, _, test_df = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )
    model = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    target_col = "target_price_t_plus_1"
    scored_test = model.predict(test_df.dropna(subset=config["forecast"]["features"] + [target_col]))
    scored_test = scored_test.dropna(subset=["pred_p50"])
    backtest_df = pd.read_csv(Path(config["paths"]["output_dir"]) / "backtest_results.csv", parse_dates=["timestamp"])
    report = build_monitoring_report(train_df, scored_test, backtest_df, config)
    save_monitoring_report(report, config["paths"]["output_dir"])
    return report


def pipeline_ablation(config: dict) -> pd.DataFrame:
    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    _, _, test_df = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )
    model = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    target_col = "target_price_t_plus_1"
    scored = model.predict(test_df.dropna(subset=config["forecast"]["features"] + [target_col]))
    scored = scored.dropna(subset=["pred_p50"])
    result = run_ablation(config, scored)
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "ablation_results.csv", index=False)
    with start_run(
        experiment="nz-battery-dispatch-ablation",
        run_name=f"{region}_{backend}",
        tags={"backend": backend, "region": region},
    ):
        log_file(str(output_dir / "ablation_results.csv"))
        for _, row in result.iterrows():
            for metric in ["realised_pnl", "equivalent_cycles", "pnl_vol_ratio_annualised"]:
                log_metrics({f"{row['variant']}_{metric}": float(row[metric])})
    return result


def pipeline_rolling_retrain(config: dict) -> pd.DataFrame:
    region = config["data"]["default_region"]
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    rolling_cfg = config.get("retraining", {})
    result = rolling_retrain(
        df,
        forecast_cfg=config["forecast"],
        monitoring_cfg=config["monitoring"],
        initial_train_days=rolling_cfg.get("initial_train_days", 60),
        step_days=rolling_cfg.get("step_days", 14),
        max_folds=rolling_cfg.get("max_folds", 8),
    )
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "rolling_retrain.csv", index=False)
    return result


def pipeline_feature_importance(config: dict) -> pd.DataFrame:
    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    model = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    if backend == "tft":
        df = read_feature_mart(config["paths"]["warehouse_path"], region)
        importance = model.variable_importance(df.tail(500))
    else:
        importance = model.feature_importance()
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    return importance


def pipeline_train_dsac(config: dict) -> tuple[str, dict]:
    """Train the distributional SAC policy on the scored forecast dataframe."""
    from nz_battery_dispatch.policy.dsac import BatteryEnv, DSACAgent, DSACConfig

    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    train_df, _, _ = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )
    forecaster = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    target_col = "target_price_t_plus_1"
    scored = forecaster.predict(train_df.dropna(subset=config["forecast"]["features"] + [target_col]))
    scored = scored.dropna(subset=["pred_p50"]).reset_index(drop=True)

    dsac_cfg = DSACConfig(**config.get("dsac", {}))
    env = BatteryEnv(scored, config)
    agent = DSACAgent(
        config=dsac_cfg,
        battery_cfg=config["battery"],
        policy_cfg=config["policy"],
    )
    metrics = agent.train(env)
    model_dir = Path(config["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{region}_dsac.pt"
    agent.save(str(model_path))

    with start_run(
        experiment="nz-battery-dispatch-dsac",
        run_name=f"{region}_rl{dsac_cfg.risk_level:.2f}",
        tags={"region": region, "risk_level": str(dsac_cfg.risk_level)},
    ):
        log_params_flat(config.get("dsac", {}), prefix="dsac")
        log_params_flat(config["battery"], prefix="battery")
        log_metrics(metrics)
        log_file(str(model_path))

    return str(model_path), metrics


def pipeline_backtest_dsac(config: dict) -> tuple[dict, dict]:
    """Run backtest using the trained DSAC agent as the dispatch policy."""
    from nz_battery_dispatch.policy.dsac import DSACAgent

    region = config["data"]["default_region"]
    backend = config["forecast"].get("backend", "gbr")
    df = read_feature_mart(config["paths"]["warehouse_path"], region)
    _, _, test_df = temporal_split(
        df,
        train_fraction=config["data"]["train_fraction"],
        val_fraction=config["data"]["val_fraction"],
    )
    forecaster = load_forecaster(config["paths"]["model_dir"], region, backend=backend)
    target_col = "target_price_t_plus_1"
    scored_test = forecaster.predict(test_df.dropna(subset=config["forecast"]["features"] + [target_col]))
    scored_test = scored_test.dropna(subset=["pred_p50"])

    agent = DSACAgent.load(str(Path(config["paths"]["model_dir"]) / f"{region}_dsac.pt"))
    out_df, metrics = run_backtest(scored_test, config, policy=agent)

    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_dir / "backtest_results_dsac.csv", index=False)
    with open(output_dir / "backtest_metrics_dsac.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with start_run(
        experiment="nz-battery-dispatch-backtest",
        run_name=f"{region}_dsac",
        tags={"region": region, "policy": "dsac"},
    ):
        log_metrics(metrics)
        log_file(str(output_dir / "backtest_metrics_dsac.json"))

    return metrics, {"policy": "dsac"}
