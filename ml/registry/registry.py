"""Local model registry with versioning and stage management.

Provides a lightweight, JSON-file-backed model registry for environments
where a full MLflow Model Registry is not available.  Each model entry
tracks version, stage (staging/production/archived), metrics, and the
path to the model artifact.

Usage::

    from ml.registry.registry import ModelRegistry

    reg = ModelRegistry()
    reg.register("intent-classifier", "ml/models/nlu/intent",
                 metrics={"accuracy": 0.94}, stage="staging")
    reg.promote("intent-classifier", version=1, stage="production")
    prod = reg.get_production("intent-classifier")
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

REGISTRY_PATH = Path(__file__).resolve().parent / "versions.json"


@dataclass
class ModelVersion:
    """A single version of a registered model."""

    name: str
    version: int
    stage: str = "none"  # none | staging | production | archived
    artifact_path: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    description: str = ""


class ModelRegistry:
    """JSON-file-backed model registry.

    Parameters
    ----------
    path:
        Path to the ``versions.json`` file.  Defaults to the one inside
        ``ml/registry/``.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else REGISTRY_PATH
        self._data: dict[str, Any] = self._load()

    # ── persistence ─────────────────────────────────────────────────

    def _load(self) -> dict[str, Any]:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except json.JSONDecodeError:
                logger.warning("Corrupt registry at {} – reinitialising", self._path)
        return {"models": []}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data, indent=2, default=str))

    # ── queries ─────────────────────────────────────────────────────

    def list_models(self) -> list[str]:
        """Return unique model names in the registry."""
        return sorted({m["name"] for m in self._data["models"]})

    def list_versions(self, name: str) -> list[ModelVersion]:
        """Return all versions of a model sorted by version number."""
        entries = [m for m in self._data["models"] if m["name"] == name]
        entries.sort(key=lambda m: m.get("version", 0))
        return [ModelVersion(**m) for m in entries]

    def get_latest(self, name: str) -> ModelVersion | None:
        """Return the latest version of a model (any stage)."""
        versions = self.list_versions(name)
        return versions[-1] if versions else None

    def get_production(self, name: str) -> ModelVersion | None:
        """Return the current production version of a model."""
        for m in reversed(self._data["models"]):
            if m["name"] == name and m.get("stage") == "production":
                return ModelVersion(**m)
        return None

    def get_staging(self, name: str) -> ModelVersion | None:
        """Return the current staging version of a model."""
        for m in reversed(self._data["models"]):
            if m["name"] == name and m.get("stage") == "staging":
                return ModelVersion(**m)
        return None

    # ── mutations ───────────────────────────────────────────────────

    def register(
        self,
        name: str,
        artifact_path: str | Path,
        *,
        metrics: dict[str, float] | None = None,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
        stage: str = "none",
        description: str = "",
    ) -> ModelVersion:
        """Register a new model version.

        Automatically increments the version number.
        """
        existing = self.list_versions(name)
        next_version = (existing[-1].version + 1) if existing else 1

        entry = ModelVersion(
            name=name,
            version=next_version,
            stage=stage,
            artifact_path=str(artifact_path),
            metrics=metrics or {},
            params=params or {},
            tags=tags or {},
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            description=description,
        )
        self._data["models"].append(asdict(entry))
        self._save()
        logger.info(
            "Registered model: name={}, version={}, stage={}",
            name, next_version, stage,
        )
        return entry

    def promote(self, name: str, version: int, stage: str) -> ModelVersion | None:
        """Transition a model version to a new stage.

        When promoting to ``"production"``, any existing production
        version of the same model is automatically archived.
        """
        target = None
        for m in self._data["models"]:
            if m["name"] == name and m.get("version") == version:
                target = m
                break
        if target is None:
            logger.warning("Model {}:{} not found", name, version)
            return None

        # If promoting to production, archive current production.
        if stage == "production":
            for m in self._data["models"]:
                if m["name"] == name and m.get("stage") == "production":
                    m["stage"] = "archived"

        target["stage"] = stage
        self._save()
        logger.info("Promoted {}:{} → {}", name, version, stage)
        return ModelVersion(**target)

    def delete_version(self, name: str, version: int) -> bool:
        """Remove a specific model version from the registry."""
        before = len(self._data["models"])
        self._data["models"] = [
            m for m in self._data["models"]
            if not (m["name"] == name and m.get("version") == version)
        ]
        removed = len(self._data["models"]) < before
        if removed:
            self._save()
            logger.info("Deleted {}:{}", name, version)
        return removed

    # ── comparison ──────────────────────────────────────────────────

    def compare(self, name: str, metric: str) -> list[dict[str, Any]]:
        """Compare all versions of a model by a specific metric.

        Returns a list of ``{"version": int, "stage": str, "value": float}``
        sorted by metric value descending.
        """
        rows: list[dict[str, Any]] = []
        for m in self._data["models"]:
            if m["name"] == name and metric in m.get("metrics", {}):
                rows.append({
                    "version": m["version"],
                    "stage": m.get("stage", "none"),
                    "value": m["metrics"][metric],
                })
        rows.sort(key=lambda r: r["value"], reverse=True)
        return rows

    # ── export ──────────────────────────────────────────────────────

    def export_model_card(self, name: str, version: int | None = None) -> str:
        """Generate a markdown model card for a model version."""
        if version:
            entry = None
            for m in self._data["models"]:
                if m["name"] == name and m.get("version") == version:
                    entry = m
                    break
        else:
            latest = self.get_latest(name)
            entry = asdict(latest) if latest else None

        if entry is None:
            return f"# {name}\n\nNo versions registered."

        lines = [
            f"# {entry['name']} v{entry['version']}",
            "",
            f"**Stage:** {entry.get('stage', 'none')}",
            f"**Created:** {entry.get('created_at', 'unknown')}",
            f"**Artifact:** `{entry.get('artifact_path', 'N/A')}`",
            "",
        ]
        if entry.get("description"):
            lines.extend(["## Description", "", entry["description"], ""])
        if entry.get("metrics"):
            lines.extend(["## Metrics", ""])
            for k, v in entry["metrics"].items():
                lines.append(f"- **{k}:** {v}")
            lines.append("")
        if entry.get("params"):
            lines.extend(["## Parameters", ""])
            for k, v in entry["params"].items():
                lines.append(f"- **{k}:** {v}")
            lines.append("")
        return "\n".join(lines)
