"""Local MLflow experiment tracking for the Phase 7 offline experiments.

A thin wrapper so experiment code does not depend on MLflow details:

* the tracking store comes from :class:`~src.utils.config.MLflowConfig` (default: the
  SQLite file ``mlruns/mlflow.db`` with artefacts in ``mlruns/artifacts``; no server;
  ``MLFLOW_TRACKING_URI`` overrides it);
* experiments are named ``<mlflow.experiment_name>-<suffix>`` (``discovr-ab-simulation``);
* parameters are flattened (``a.b.c``) and stringified; metric names are sanitised
  (``ndcg@10`` -> ``ndcg_at_10``); ``None`` / NaN metrics are skipped;
* a run that raises is ended with status ``FAILED`` and tagged with the error type;
* every run is tagged with the git commit (and whether the tree had local changes), a
  hash of the configuration file and package versions, for reproducibility;
* with ``enabled=False`` every call is a no-op, so experiments run without MLflow.

Only small artefacts are logged (reports, configuration, assignment tables). Datasets,
interaction logs, models and indexes are never logged.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from src.utils.config import MLflowConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_PARAM_CHARS = 500
METRIC_BATCH = 500
_METRIC_NAME_RE = re.compile(r"[^0-9A-Za-z_\-. /]")
TRACKED_PACKAGES = ("numpy", "pandas", "xgboost", "scipy", "mlflow")


class TrackingError(RuntimeError):
    """MLflow tracking was requested but is not available."""


def metric_name(name: str) -> str:
    """MLflow-safe metric name (``@`` -> ``_at_``, other unsupported characters -> ``_``)."""
    return _METRIC_NAME_RE.sub("_", name.replace("@", "_at_"))


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings to ``{"a.b": value}``."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(flatten(value, name))
        else:
            out[name] = value
    return out


def _param_value(value: Any) -> str:
    if isinstance(value, list | tuple | set | frozenset):
        value = json.dumps(sorted(value) if isinstance(value, set | frozenset) else list(value))
    text = str(value)
    return text if len(text) <= MAX_PARAM_CHARS else text[: MAX_PARAM_CHARS - 3] + "..."


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def reproducibility_tags(config_path: Path | None, project_root: Path | None) -> dict[str, str]:
    """Git commit, local-change flag, config hash and package versions."""
    tags: dict[str, str] = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            tags[f"version.{package}"] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            continue
    if config_path is not None and config_path.is_file():
        tags["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()[:16]
    if project_root is not None:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
            dirty = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
            tags["git_commit"] = commit
            tags["git_uncommitted_changes"] = str(bool(dirty)).lower()
        except (OSError, subprocess.SubprocessError):
            tags["git_commit"] = "unknown"
    return tags


class ExperimentTracker:
    """Log runs of one MLflow experiment to the configured local store."""

    def __init__(
        self,
        config: MLflowConfig,
        suffix: str,
        *,
        enabled: bool | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        self.enabled = config.enabled if enabled is None else enabled
        self.experiment_name = f"{config.experiment_name}-{suffix}"
        self.base_tags = dict(tags or {})
        self.experiment_id: str | None = None
        self._mlflow: Any = None
        if not self.enabled:
            return
        try:
            import mlflow
        except ImportError as exc:
            raise TrackingError(
                'MLflow is not installed: pip install -e ".[tracking]", or run with --no-mlflow'
            ) from exc
        self._mlflow = mlflow
        if config.tracking_uri.startswith("sqlite:"):
            config.tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(config.tracking_uri)
        existing = mlflow.get_experiment_by_name(self.experiment_name)
        if existing is None:
            config.artifact_dir.mkdir(parents=True, exist_ok=True)
            self.experiment_id = mlflow.create_experiment(
                self.experiment_name, artifact_location=config.artifact_dir.as_uri()
            )
        else:
            self.experiment_id = existing.experiment_id
        logger.info(
            "MLflow experiment %s (id %s) at %s",
            self.experiment_name,
            self.experiment_id,
            config.tracking_uri,
        )

    # ------------------------------------------------------------------ #
    @contextmanager
    def run(
        self, name: str, *, nested: bool = False, tags: Mapping[str, str] | None = None
    ) -> Iterator[str | None]:
        """Start a run; yields its id (``None`` when disabled). Failures are recorded."""
        if not self.enabled:
            yield None
            return
        mlflow = self._mlflow
        run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=name,
            nested=nested,
            tags={**self.base_tags, **(tags or {})},
        )
        try:
            yield run.info.run_id
        except BaseException as exc:
            mlflow.set_tag("error_type", type(exc).__name__)
            mlflow.set_tag("error_message", str(exc)[:MAX_PARAM_CHARS])
            mlflow.end_run(status="KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
            raise
        mlflow.end_run(status="FINISHED")

    def log_params(self, params: Mapping[str, Any]) -> None:
        """Log flattened, stringified parameters of the active run."""
        if self.enabled and params:
            flat = {k: _param_value(v) for k, v in flatten(params).items()}
            self._mlflow.log_params(flat)

    def log_metrics(self, metrics: Mapping[str, Any]) -> int:
        """Log finite numeric metrics (flattened, sanitised names); returns how many."""
        if not self.enabled:
            return 0
        flat = {metric_name(k): float(v) for k, v in flatten(metrics).items() if _finite(v)}
        items = list(flat.items())
        for i in range(0, len(items), METRIC_BATCH):  # stay under MLflow's batch limit
            self._mlflow.log_metrics(dict(items[i : i + METRIC_BATCH]))
        return len(flat)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        """Set string tags on the active run."""
        if self.enabled and tags:
            self._mlflow.set_tags({k: _param_value(v) for k, v in tags.items()})

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Copy a (small) file into the active run's artefacts."""
        if self.enabled:
            self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_dict(self, data: Mapping[str, Any], name: str) -> None:
        """Store ``data`` as a JSON artefact of the active run."""
        if self.enabled:
            self._mlflow.log_dict(json.loads(json.dumps(data, default=str)), name)
