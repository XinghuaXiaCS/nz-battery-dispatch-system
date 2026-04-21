from __future__ import annotations

import argparse
import json
from pathlib import Path

from nz_battery_dispatch.config import load_config
from nz_battery_dispatch.orchestration.pipeline import (
    pipeline_ablation,
    pipeline_backtest,
    pipeline_backtest_dsac,
    pipeline_bootstrap,
    pipeline_build_warehouse,
    pipeline_feature_importance,
    pipeline_ingest_emi,
    pipeline_monitor,
    pipeline_rolling_retrain,
    pipeline_train_dsac,
    pipeline_train_forecast,
)


def _ensure_dirs(cfg: dict) -> None:
    for key in ["warehouse_dir", "output_dir", "model_dir", "artifact_dir"]:
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="NZ Battery Dispatch Decision Support System CLI")
    parser.add_argument(
        "command",
        choices=[
            "bootstrap-sample-data",
            "ingest-emi",
            "build-warehouse",
            "train-forecast",
            "backtest",
            "monitor",
            "ablate",
            "rolling-retrain",
            "feature-importance",
            "train-dsac",
            "backtest-dsac",
        ],
    )
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--months-back", type=int, default=3, help="How many months of EMI history to fetch")
    args = parser.parse_args()

    cfg = load_config(args.config).raw
    _ensure_dirs(cfg)

    if args.command == "bootstrap-sample-data":
        pipeline_bootstrap(cfg)
    elif args.command == "ingest-emi":
        paths = pipeline_ingest_emi(cfg, months_back=args.months_back)
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    elif args.command == "build-warehouse":
        pipeline_build_warehouse(cfg)
    elif args.command == "train-forecast":
        path, metrics = pipeline_train_forecast(cfg)
        print(json.dumps({"model_path": path, "metrics": metrics}, indent=2))
    elif args.command == "backtest":
        metrics, scenarios = pipeline_backtest(cfg)
        print(json.dumps({"metrics": metrics, "scenarios": scenarios}, indent=2))
    elif args.command == "monitor":
        report = pipeline_monitor(cfg)
        print(json.dumps(report, indent=2))
    elif args.command == "ablate":
        df = pipeline_ablation(cfg)
        print(df.to_string(index=False))
    elif args.command == "rolling-retrain":
        df = pipeline_rolling_retrain(cfg)
        print(df.to_string(index=False))
    elif args.command == "feature-importance":
        df = pipeline_feature_importance(cfg)
        print(df.head(20).to_string(index=False))
    elif args.command == "train-dsac":
        path, metrics = pipeline_train_dsac(cfg)
        print(json.dumps({"model_path": path, "metrics": metrics}, indent=2))
    elif args.command == "backtest-dsac":
        metrics, _ = pipeline_backtest_dsac(cfg)
        print(json.dumps({"metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
