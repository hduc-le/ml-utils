from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from ml_utils.tracking import MLflowHelper, fetch_runs_by_name


def test_mlflow_helper_logs_artifacts_without_cwd_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    logged_files: list[tuple[str, bool]] = []

    mock_mlflow = MagicMock()
    mock_mlflow.get_experiment_by_name.return_value = None

    def capture_artifact(path: str, artifact_path: str | None = None) -> None:
        logged_files.append((Path(path).name, Path(path).is_file()))

    mock_mlflow.log_artifact.side_effect = capture_artifact

    helper = MLflowHelper(
        experiment_name="exp-1",
        tracking_url="http://localhost:5000",
        artifact_location="gs://bkt/mlflow",
        mlflow_client=mock_mlflow,
    )
    helper.log_yaml({"a": 1}, "cfg")
    helper.log_dataframe(pd.DataFrame({"x": [1, 2]}), "metrics_df")
    helper.log_text("hello", "notes")

    assert logged_files == [
        ("cfg.yaml", True),
        ("metrics_df.csv", True),
        ("notes.txt", True),
    ]
    assert list(tmp_path.iterdir()) == []


def test_fetch_runs_and_model_uri_validation() -> None:
    mock_mlflow = MagicMock()
    mock_mlflow.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="42"
    )
    mock_mlflow.search_runs.return_value = pd.DataFrame(
        {"artifact_uri": ["gs://bkt/exp/run1/artifacts/"]}
    )

    helper = MLflowHelper(
        experiment_name="exp-1",
        tracking_url="http://localhost:5000",
        mlflow_client=mock_mlflow,
    )
    assert (
        helper.get_model_uri_from_latest_run("baseline")
        == "gs://bkt/exp/run1/artifacts/model"
    )
    mock_mlflow.search_runs.assert_called_once()
    call_kwargs = mock_mlflow.search_runs.call_args.kwargs
    assert call_kwargs["experiment_ids"] == ["42"]

    mock_mlflow.get_experiment_by_name.return_value = None
    with pytest.raises(ValueError, match="not found"):
        fetch_runs_by_name(
            "baseline",
            "missing-exp",
            "http://localhost:5000",
            mlflow_client=mock_mlflow,
        )

    mock_mlflow.get_experiment_by_name.return_value = SimpleNamespace(
        experiment_id="42"
    )
    mock_mlflow.search_runs.return_value = pd.DataFrame()
    with pytest.raises(ValueError, match="No finished runs"):
        fetch_runs_by_name(
            "baseline",
            "exp-1",
            "http://localhost:5000",
            mlflow_client=mock_mlflow,
        )


def test_mlflow_helper_logging_methods_and_uri_restoration() -> None:
    current_uri = {"value": "http://primary:5000"}
    mock_mlflow = MagicMock()
    mock_mlflow.get_tracking_uri.side_effect = lambda: current_uri["value"]
    mock_mlflow.set_tracking_uri.side_effect = lambda u: current_uri.__setitem__(
        "value", u
    )
    mock_mlflow.get_experiment_by_name.return_value = SimpleNamespace(experiment_id="7")
    mock_mlflow.search_runs.return_value = pd.DataFrame(
        {"artifact_uri": ["gs://bkt/run/artifacts"]}
    )

    helper = MLflowHelper(
        experiment_name="exp-1",
        tracking_url="http://primary:5000",
        mlflow_client=mock_mlflow,
    )
    helper.start_run("r1")
    helper.log_params({"lr": 0.1})
    helper.log_metrics({"auc": 0.9})
    helper.log_figure("fig-obj", "f.html")
    helper.log_image("/tmp/a.png", "images")
    helper.log_plot((1, 2), lambda a, b: f"sum={a + b}", "tuple.html")
    helper.log_plot(5, lambda a: f"val={a}", "single.html")
    helper.end_run()

    mock_mlflow.start_run.assert_called_once_with(run_name="r1")
    mock_mlflow.log_params.assert_called_once_with({"lr": 0.1})
    mock_mlflow.log_metrics.assert_called_once_with({"auc": 0.9})
    mock_mlflow.log_artifact.assert_called_once_with("/tmp/a.png", "images")
    mock_mlflow.log_figure.assert_any_call("sum=3", "tuple.html")
    mock_mlflow.log_figure.assert_any_call("val=5", "single.html")
    mock_mlflow.end_run.assert_called_once()

    # Overriding tracking_url restores the previous global tracking URI.
    uri = helper.get_artifact_uri_from_latest_run(
        "r1", tracking_url="http://secondary:5000"
    )
    assert uri == "gs://bkt/run/artifacts"
    assert current_uri["value"] == "http://primary:5000"

    for bad_name in ("", ".", "..", "/"):
        with pytest.raises(ValueError, match="Invalid artifact name"):
            helper.log_text("x", bad_name)
