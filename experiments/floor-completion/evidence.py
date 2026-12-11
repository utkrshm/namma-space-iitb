"""Input admission and bounded support utilities for the Coffee Room test."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CAPTURE = Path("/home/utkarsh/data/room_datasets/coffee_room/iphone/long_capture")


@dataclass(frozen=True)
class FrameEvidence:
    frame_id: str
    source: str
    path: Path
    provenance: str


def discover_frame_evidence(capture: Path, mvsa: Path | None = None,
                            da2: Path | None = None) -> list[FrameEvidence]:
    """Admit only present inputs, preferring reference depth then WP2 depth."""
    capture = Path(capture)
    image_dir = capture / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Coffee Room image directory is missing: {image_dir}")

    frames = sorted(path.stem for path in image_dir.glob("frame_*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No frame_*.jpg images found in {image_dir}")

    evidence = []
    for frame_id in frames:
        options = (
            ("reference_depth", capture / "reference_depth" / f"{frame_id}.png",
             "mesh-rendered reference depth; input evidence, not independent ground truth"),
            ("wp2_mvsa_raw", Path(mvsa) / f"{frame_id}.npy" if mvsa else None,
             "WP2 raw MVSA depth"),
            ("wp2_da2_fallback", Path(da2) / f"{frame_id}.npy" if da2 else None,
             "WP2 DA2 fallback depth"),
        )
        for source, path, provenance in options:
            if path is not None and path.is_file():
                evidence.append(FrameEvidence(frame_id, source, path, provenance))
                break
    return evidence


def require_independent_sfm(path: Path | None) -> Path:
    """Require a separately estimated SfM model; never substitute supplied poses."""
    if path is None:
        raise FileNotFoundError(
            "Independent SfM model not configured. Provide --sfm-model from an "
            "independent reconstruction; supplied MuSHRoom poses are not a substitute."
        )
    model = Path(path)
    if not model.exists():
        raise FileNotFoundError(f"Independent SfM model does not exist: {model}")
    return model


def bounded_footprint(points, cell_size: float, min_observations: int = 1):
    """Return occupied grid cells only; no bridging gaps or invented points."""
    import numpy as np

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        raise ValueError("Footprint evidence must be a nonempty Nx2 array")
    if not np.isfinite(points).all() or not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("Footprint evidence and cell size must be finite; size > 0")
    if min_observations < 1:
        raise ValueError("min_observations must be positive")
    cells, counts = np.unique(np.floor(points / cell_size).astype(int), axis=0, return_counts=True)
    return cells[counts >= min_observations]
