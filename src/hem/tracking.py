"""Optional MLflow logging. Turns into a no-op when disabled or not installed."""

from __future__ import annotations

from contextlib import contextmanager


class Tracker:
    def __init__(self, enabled: bool, experiment: str, tracking_uri: str | None = None):
        self.enabled = enabled
        self.mlflow = None
        if enabled:
            try:
                import mlflow
            except ImportError:
                self.enabled = False
                return
            if tracking_uri:
                mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment)
            self.mlflow = mlflow

    @contextmanager
    def run(self, name: str, params: dict):
        if not self.enabled:
            yield
            return
        with self.mlflow.start_run(run_name=name):
            self.mlflow.log_params({k: str(v) for k, v in params.items()})
            yield

    def log(self, metrics: dict, step: int) -> None:
        if self.enabled:
            clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
            self.mlflow.log_metrics(clean, step=step)
