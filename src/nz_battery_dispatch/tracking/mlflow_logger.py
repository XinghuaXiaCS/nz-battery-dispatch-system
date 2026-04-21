"""Lightweight MLflow tracking for the training, backtesting and ablation pipelines.

MLflow is optional: if it is not installed, the helpers degrade to no-ops so the
base pipeline still works. When it IS installed, we get a full audit trail of
hyperparameters, metrics, model artefacts, and config snapshots per run.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

try:
    import mlflow  # type: ignore

    _HAS_MLFLOW = True
except Exception:  # pragma: no cover
    _HAS_MLFLOW = False


def _default_tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns")


def _setup(experiment: str) -> None:
    mlflow.set_tracking_uri(_default_tracking_uri())
    mlflow.set_experiment(experiment)


@contextmanager
def start_run(experiment: str, run_name: str, tags: dict[str, str] | None = None) -> Iterator[Any]:
    """Context manager that wraps ``mlflow.start_run``; a no-op when MLflow is absent."""
    if not _HAS_MLFLOW:
        yield None
        return
    _setup(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        yield run


def log_params_flat(params: dict[str, Any], prefix: str = "") -> None:
    """Log a possibly nested dict by flattening keys with dot notation."""
    if not _HAS_MLFLOW:
        return
    flat: dict[str, Any] = {}
    _flatten(params, prefix=prefix, out=flat)
    # MLflow limits param-value length; truncate defensively.
    for k, v in flat.items():
        mlflow.log_param(k[:250], str(v)[:500])


def _flatten(d: dict[str, Any], prefix: str, out: dict[str, Any]) -> None:
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            _flatten(v, prefix=key, out=out)
        elif isinstance(v, (list, tuple)):
            out[key] = ",".join(str(x) for x in v)
        else:
            out[key] = v


def log_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    if not _HAS_MLFLOW:
        return
    for k, v in metrics.items():
        if v is None:
            continue
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        name = f"{prefix}_{k}" if prefix else str(k)
        mlflow.log_metric(name[:250], val)


def log_json(obj: Any, artifact_path: str) -> None:
    if not _HAS_MLFLOW:
        return
    tmp = Path("/tmp") / artifact_path
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    mlflow.log_artifact(str(tmp), artifact_path=Path(artifact_path).parent.as_posix() or None)


def log_file(local_path: str | Path, artifact_path: str | None = None) -> None:
    if not _HAS_MLFLOW:
        return
    mlflow.log_artifact(str(local_path), artifact_path=artifact_path)


def has_mlflow() -> bool:
    return _HAS_MLFLOW
