from __future__ import annotations

import logging
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

logger = logging.getLogger(__name__)
_tracking_uri_lock = threading.Lock()


def _import_mlflow() -> Any:
    import mlflow

    return mlflow


def _sanitize_artifact_name(name: str) -> str:
    safe_name = Path(name).name
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError(f"Invalid artifact name: '{name}'.")
    return safe_name


def fetch_runs_by_name(
    run_name: str,
    experiment_name: str,
    tracking_uri: str,
    max_results: int = 1,
    mlflow_client: Any = None,
) -> pd.DataFrame:
    """Fetch finished MLflow runs matching ``run_name`` ordered by newest first."""
    mlflow = mlflow_client if mlflow_client is not None else _import_mlflow()
    with _tracking_uri_lock:
        previous_uri = mlflow.get_tracking_uri()
        if previous_uri != tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise ValueError(f"MLflow experiment '{experiment_name}' not found.")

            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=(
                    f"tags.mlflow.runName LIKE '{run_name}' AND status = 'FINISHED'"
                ),
                order_by=["start_time DESC"],
                max_results=max_results,
            )
            if runs.empty:
                raise ValueError(
                    f"No finished runs found with run name '{run_name}' "
                    f"in experiment '{experiment_name}'."
                )
            return runs
        finally:
            if previous_uri != tracking_uri:
                mlflow.set_tracking_uri(previous_uri)


class MLflowHelper:
    """Convenience wrapper around MLflow experiment tracking and artifact logging."""

    def __init__(
        self,
        experiment_name: str,
        tracking_url: str,
        artifact_location: str | None = None,
        mlflow_client: Any = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.tracking_url = tracking_url
        self.artifact_location = artifact_location
        self._mlflow = mlflow_client if mlflow_client is not None else _import_mlflow()
        self.setup_mlflow()

    def setup_mlflow(self) -> None:
        """Configure the MLflow tracking URI and create/select the experiment."""
        with _tracking_uri_lock:
            self._mlflow.set_tracking_uri(self.tracking_url)
            if self._mlflow.get_experiment_by_name(self.experiment_name) is None:
                self._mlflow.create_experiment(
                    self.experiment_name, artifact_location=self.artifact_location
                )
            self._mlflow.set_experiment(self.experiment_name)
        logger.info("Configured MLflow experiment '%s'", self.experiment_name)

    def start_run(self, run_name: str | None = None) -> Any:
        """Start an MLflow run context manager."""
        return self._mlflow.start_run(run_name=run_name)

    def end_run(self) -> None:
        """End the active MLflow run."""
        self._mlflow.end_run()

    def log_yaml(self, yaml_dict: dict[str, Any], name: str) -> None:
        """Serialize a mapping to YAML in a temp directory and log it as an artifact."""
        safe_name = _sanitize_artifact_name(name)
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / f"{safe_name}.yaml"
            file_path.write_text(yaml.safe_dump(yaml_dict), encoding="utf-8")
            self._mlflow.log_artifact(str(file_path))
        logger.info("Logged YAML artifact %s.yaml", safe_name)

    def log_dataframe(self, df: pd.DataFrame, name: str) -> None:
        """Serialize a DataFrame to CSV in a temp dir and log it as an artifact."""
        safe_name = _sanitize_artifact_name(name)
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / f"{safe_name}.csv"
            df.to_csv(file_path, index=False)
            self._mlflow.log_artifact(str(file_path))
        logger.info("Logged DataFrame artifact %s.csv", safe_name)

    def log_text(self, text: str, name: str) -> None:
        """Write text to a temp file and log it as an MLflow artifact."""
        safe_name = _sanitize_artifact_name(name)
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / f"{safe_name}.txt"
            file_path.write_text(text, encoding="utf-8")
            self._mlflow.log_artifact(str(file_path))
        logger.info("Logged text artifact %s.txt", safe_name)

    def log_plot(self, args: Any, plot_func: Callable[..., Any], fp: str) -> None:
        """Generate a figure via ``plot_func`` and log it to MLflow."""
        call_args = args if isinstance(args, tuple) else (args,)
        fig = plot_func(*call_args)
        self._mlflow.log_figure(fig, fp)
        logger.info("Logged plot %s", fp)

    def log_figure(self, fig: Any, name: str) -> None:
        """Log a figure object as an artifact in MLflow."""
        self._mlflow.log_figure(fig, name)
        logger.info("Logged figure %s", name)

    def log_params(self, params: dict[str, Any]) -> None:
        """Log a dictionary of parameters."""
        self._mlflow.log_params(params)
        logger.info("Logged %d parameters", len(params))

    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Log a dictionary of metrics."""
        self._mlflow.log_metrics(metrics)
        logger.info("Logged %d metrics", len(metrics))

    def log_image(self, image_path: str | Path, artifact_path: str) -> None:
        """Log a local image file as an MLflow artifact."""
        self._mlflow.log_artifact(str(image_path), artifact_path)
        logger.info("Logged image %s to %s", image_path, artifact_path)

    def get_artifact_uri_from_latest_run(
        self,
        run_name: str,
        experiment_name: str | None = None,
        tracking_url: str | None = None,
    ) -> str:
        """Return the artifact URI of the latest finished run matching ``run_name``."""
        target_experiment = experiment_name or self.experiment_name
        target_uri = tracking_url or self.tracking_url
        runs = fetch_runs_by_name(
            run_name=run_name,
            experiment_name=target_experiment,
            tracking_uri=target_uri,
            max_results=1,
            mlflow_client=self._mlflow,
        )
        return str(runs.iloc[0]["artifact_uri"])

    def get_model_uri_from_latest_run(
        self,
        run_name: str,
        experiment_name: str | None = None,
        tracking_url: str | None = None,
    ) -> str:
        """Return the ``.../model`` URI of the latest finished run for ``run_name``."""
        artifact_uri = self.get_artifact_uri_from_latest_run(
            run_name=run_name,
            experiment_name=experiment_name,
            tracking_url=tracking_url,
        )
        return f"{artifact_uri.rstrip('/')}/model"
