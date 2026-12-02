"""Experiment tracking: MLflow when installed and requested, otherwise a JSONL log under ``runs/``."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Tracker:
    def __init__(
        self,
        use_mlflow: bool = False,
        experiment: str = "researchiq",
        runs_dir: str | Path = "runs",
        tracking_uri: str | None = None,
    ) -> None:
        self.runs_dir = Path(runs_dir)
        self._mlflow = None
        if use_mlflow:
            import mlflow

            # SQLite backend: MLflow's file store is deprecated. Browse with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
            mlflow.set_tracking_uri(tracking_uri or "sqlite:///mlflow.db")
            mlflow.set_experiment(experiment)
            self._mlflow = mlflow

    def log_run(
        self, name: str, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str] | None = None
    ) -> None:
        flat_metrics = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if self._mlflow is not None:
            # MLflow metric names allow only [A-Za-z0-9_\-. :/], so "recall@5" is logged as "recall_at_5".
            mlflow_metrics = {k.replace("@", "_at_"): v for k, v in flat_metrics.items()}
            with self._mlflow.start_run(run_name=name):
                self._mlflow.log_params({k: str(v) for k, v in params.items()})
                self._mlflow.log_metrics(mlflow_metrics)
                if tags:
                    self._mlflow.set_tags(tags)
            return
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with (self.runs_dir / "experiments.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "name": name,
                        "params": params,
                        "metrics": flat_metrics,
                        "tags": tags or {},
                    }
                )
                + "\n"
            )
