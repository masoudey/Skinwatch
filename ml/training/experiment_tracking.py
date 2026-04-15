"""MLflow experiment tracking integration for all SkinWatch training scripts.

Provides a unified interface for logging parameters, metrics, artifacts,
and model registrations.  When MLflow is not installed or tracking is
disabled via ``MLFLOW_TRACKING_ENABLED=false``, all operations become
silent no-ops so training scripts run without modification.

Usage in a training script::

    from ml.training.experiment_tracking import ExperimentTracker

    tracker = ExperimentTracker(experiment="skinwatch-intent", run_name="distilbert-v2")
    with tracker:
        tracker.log_params({"model": "distilbert", "lr": 3e-5, "epochs": 4})
        trainer.train()
        tracker.log_metrics({"accuracy": 0.94, "f1": 0.91})
        tracker.log_artifact(args.output / "config.json")
        tracker.register_model(args.output, name="intent-classifier", stage="staging")
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from loguru import logger

# ── Check if MLflow is available ────────────────────────────────────────

_MLFLOW_AVAILABLE = False
try:
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient

    _MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    MlflowClient = None  # type: ignore[assignment, misc]


def is_tracking_enabled() -> bool:
    """Return True if MLflow tracking is available and not explicitly disabled."""
    if not _MLFLOW_AVAILABLE:
        return False
    return os.environ.get("MLFLOW_TRACKING_ENABLED", "true").lower() in ("true", "1", "yes")


class ExperimentTracker:
    """Unified MLflow experiment tracker with graceful fallback.

    Parameters
    ----------
    experiment:
        MLflow experiment name (e.g. ``"skinwatch-intent"``).
    run_name:
        Optional human-readable run name.
    tracking_uri:
        MLflow tracking server URI.  Defaults to ``MLFLOW_TRACKING_URI``
        env var or local ``./mlruns``.
    tags:
        Additional tags to attach to the run.
    """

    def __init__(
        self,
        experiment: str = "skinwatch",
        run_name: str | None = None,
        tracking_uri: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        self._experiment = experiment
        self._run_name = run_name
        self._tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "./mlruns")
        self._tags = tags or {}
        self._enabled = is_tracking_enabled()
        self._run: Any = None
        self._start_time: float = 0.0

    # ── Context manager ─────────────────────────────────────────────

    def __enter__(self) -> ExperimentTracker:
        if not self._enabled:
            logger.info("MLflow tracking disabled – metrics will only be printed")
            return self

        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(self._experiment)
        self._run = mlflow.start_run(run_name=self._run_name, tags=self._tags)
        self._start_time = time.monotonic()
        logger.info(
            "MLflow run started: experiment={}, run_id={}",
            self._experiment,
            self._run.info.run_id,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._enabled or self._run is None:
            return
        duration = time.monotonic() - self._start_time
        mlflow.log_metric("training_duration_seconds", round(duration, 2))
        mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        status = "FAILED" if exc_type else "FINISHED"
        logger.info("MLflow run {} (duration={:.1f}s)", status, duration)

    # ── Logging ─────────────────────────────────────────────────────

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters."""
        if self._enabled and self._run:
            # MLflow only accepts str/int/float params.
            safe = {k: str(v) if not isinstance(v, (int, float)) else v for k, v in params.items()}
            mlflow.log_params(safe)
        logger.info("Params: {}", params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics."""
        if self._enabled and self._run:
            mlflow.log_metrics(metrics, step=step)
        logger.info("Metrics (step={}): {}", step, metrics)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        """Log a single metric."""
        if self._enabled and self._run:
            mlflow.log_metric(key, value, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        """Log a file as an artifact."""
        path = Path(path)
        if not path.exists():
            logger.warning("Artifact not found: {}", path)
            return
        if self._enabled and self._run:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
            logger.info("Logged artifact: {}", path.name)

    def log_artifacts(self, directory: str | Path, artifact_path: str | None = None) -> None:
        """Log all files in a directory as artifacts."""
        directory = Path(directory)
        if not directory.exists():
            logger.warning("Artifact directory not found: {}", directory)
            return
        if self._enabled and self._run:
            mlflow.log_artifacts(str(directory), artifact_path=artifact_path)
            logger.info("Logged artifacts from: {}", directory)

    def log_dict(self, data: dict[str, Any], filename: str) -> None:
        """Log a dictionary as a JSON artifact."""
        if self._enabled and self._run:
            mlflow.log_dict(data, filename)

    def set_tag(self, key: str, value: str) -> None:
        """Set a tag on the active run."""
        if self._enabled and self._run:
            mlflow.set_tag(key, value)

    # ── Model registration ──────────────────────────────────────────

    def register_model(
        self,
        model_path: str | Path,
        name: str,
        stage: str = "None",
    ) -> str | None:
        """Register a model in the MLflow Model Registry.

        Parameters
        ----------
        model_path:
            Path to the model directory (HuggingFace checkpoint).
        name:
            Registry name (e.g. ``"skinwatch-intent-classifier"``).
        stage:
            Model stage: ``"None"``, ``"Staging"``, ``"Production"``,
            or ``"Archived"``.

        Returns
        -------
        The model version string, or None if tracking is disabled.
        """
        if not self._enabled or self._run is None:
            logger.info("Model registration skipped (tracking disabled)")
            return None

        model_path = Path(model_path)
        model_uri = f"runs:/{self._run.info.run_id}/model"

        # Log the model directory as artifacts.
        mlflow.log_artifacts(str(model_path), artifact_path="model")

        # Register in the model registry.
        result = mlflow.register_model(model_uri, name)
        version = result.version

        if stage and stage != "None":
            client = MlflowClient()
            client.transition_model_version_stage(
                name=name,
                version=version,
                stage=stage,
            )

        logger.info(
            "Registered model: name={}, version={}, stage={}",
            name, version, stage,
        )
        return str(version)

    # ── HuggingFace Trainer integration ─────────────────────────────

    def get_report_to(self) -> str:
        """Return the ``report_to`` value for HuggingFace ``TrainingArguments``.

        Returns ``"mlflow"`` if tracking is enabled, ``"none"`` otherwise.
        """
        return "mlflow" if self._enabled else "none"

    @property
    def run_id(self) -> str | None:
        if self._run:
            return self._run.info.run_id
        return None


# ═══════════════════════════════════════════════════════════════════════
#  HuggingFace Trainer callback
# ═══════════════════════════════════════════════════════════════════════


class MLflowCallback:
    """Lightweight callback compatible with HuggingFace Trainer.

    Logs training/eval metrics at each logging step.  Unlike the built-in
    ``MLflowCallback`` in ``transformers``, this uses our
    :class:`ExperimentTracker` for consistency.
    """

    def __init__(self, tracker: ExperimentTracker) -> None:
        self._tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs) -> None:
        if logs is None:
            return
        step = state.global_step
        metrics = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        self._tracker.log_metrics(metrics, step=step)

    def on_train_end(self, args, state, control, **kwargs) -> None:
        if state.best_metric is not None:
            self._tracker.log_metric("best_metric", state.best_metric)


# ═══════════════════════════════════════════════════════════════════════
#  Convenience: auto-configure report_to in build_training_args
# ═══════════════════════════════════════════════════════════════════════


@contextmanager
def tracked_run(
    experiment: str,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
):
    """Context manager that yields an :class:`ExperimentTracker`.

    Example::

        with tracked_run("skinwatch-intent", "v2-lr3e5") as tracker:
            training_args = build_training_args(
                TrainingArguments,
                report_to=tracker.get_report_to(),
                ...
            )
    """
    tracker = ExperimentTracker(experiment=experiment, run_name=run_name, tags=tags)
    with tracker:
        yield tracker
