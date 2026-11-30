"""Resolve model assets from project-relative defaults or environment overrides."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPaths:
    """Default locations for downloaded model assets and upstream source checkouts."""

    root: Path
    code_root: Path

    def weights(self, model: str) -> Path:
        """Return the asset directory for a named model."""
        return self.root / model

    def code(self, project: str) -> Path:
        """Return the checkout directory for an upstream project."""
        return self.code_root / project


def get_model_paths(project_root: Path | None = None) -> ModelPaths:
    """Resolve defaults relative to the checkout, allowing explicit deployments."""
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    return ModelPaths(
        root=Path(os.environ.get("MAKE_TWIN_WEIGHTS", root / "weights")).expanduser(),
        code_root=Path(os.environ.get("MAKE_TWIN_MODEL_CODE", root / "model-code")).expanduser(),
    )
