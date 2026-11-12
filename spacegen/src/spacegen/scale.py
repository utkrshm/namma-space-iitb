"""Metric scale: metres per world (SfM) unit, with an error bar and the evidence used.

A single moving phone gives no metric scale; SfM units are arbitrary. Each cue gives a
*vote*: a metres-per-unit value and a relative standard error (1σ, in log space, so ×/÷).
Used votes are combined by an inverse-variance weighted mean of log(metres per unit).

- **Camera height prior** (always used): a handheld phone is held at about
  ``assumed_camera_height_m`` above the floor (default 1.5 m ± 0.15 m: chest-to-eye height
  of adults while filming). ``metres_per_unit = assumed / camera height (world units)``.
  It is only as right as the floor (`spacegen.floor`): with the bed top taken for the
  floor it was 1.6× too small.
- **Metric depth** (`metric_depth_vote`, reported but not used by default): Depth
  Anything V2 Metric's per-image fit to the SfM points (``depth/metric/scale.json``).
  On the test captures it disagrees with the camera-height prior by 1.3–2× in a
  different direction per capture, so it is evidence, not a vote, until checked against
  a known length. Any future metric cue (a better metric-depth model, a door or a known
  object) plugs in as another `ScaleVote`.

Sanity checks (reported, never used): the ceiling height implied by the scale should lie
within ``CEILING_RANGE_M`` (2.4–3.2 m for homes and hostel rooms).

Output (`estimate_scale`): a JSON-ready dict with ``metres_per_unit``, ``low`` and
``high`` (×/÷ one standard error), ``relative_error``, ``votes`` (every vote, used or not,
with what camera height in metres it implies) and ``checks``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ASSUMED_CAMERA_HEIGHT_M = 1.5
CAMERA_HEIGHT_ERROR_M = 0.15
CEILING_RANGE_M = (2.4, 3.2)


@dataclass
class ScaleVote:
    name: str
    metres_per_unit: float
    relative_error: float  # 1σ of log(metres per unit)
    used: bool
    note: str = ""


def camera_height_vote(
    camera_height_units: float,
    assumed_camera_height_m: float = ASSUMED_CAMERA_HEIGHT_M,
    error_m: float = CAMERA_HEIGHT_ERROR_M,
) -> ScaleVote:
    """The prior: the phone is held ``assumed_camera_height_m`` ± ``error_m`` above the floor."""
    return ScaleVote(
        "camera_height_prior",
        assumed_camera_height_m / camera_height_units,
        error_m / assumed_camera_height_m,
        True,
        f"phone held {assumed_camera_height_m} ± {error_m} m above the floor",
    )


def metric_depth_vote(scale_json, used: bool = False) -> ScaleVote | None:
    """From ``depth/metric/scale.json`` (per image ``scale``: SfM units per metre); the
    error is the spread (median absolute deviation of the log) between images. None when
    the file is missing or empty."""
    path = Path(scale_json)
    if not path.exists():
        return None
    entries = json.loads(path.read_text())
    scales = np.array([e["scale"] for e in entries.values() if e.get("scale", 0) > 0])
    if not len(scales):
        return None
    logs = np.log(1 / scales)
    spread = 1.4826 * float(np.median(np.abs(logs - np.median(logs))))
    return ScaleVote(
        "metric_depth",
        float(np.exp(np.median(logs))),
        max(spread, 0.05),
        used,
        f"Depth Anything V2 Metric, median over {len(scales)} images",
    )


def estimate_scale(
    camera_height_units: float,
    assumed_camera_height_m: float = ASSUMED_CAMERA_HEIGHT_M,
    camera_height_error_m: float = CAMERA_HEIGHT_ERROR_M,
    votes: list[ScaleVote] | tuple = (),
    ceiling_height_units: float | None = None,
) -> dict:
    """Metres per world unit from the camera-height prior and any extra ``votes`` (see
    the module docstring); ``ceiling_height_units`` (floor to ceiling, world units) adds a
    sanity check."""
    prior = camera_height_vote(camera_height_units, assumed_camera_height_m, camera_height_error_m)
    everything = [prior, *[vote for vote in votes if vote is not None]]
    used = [vote for vote in everything if vote.used]

    weights = np.array([1 / vote.relative_error**2 for vote in used])
    logs = np.array([math.log(vote.metres_per_unit) for vote in used])
    log_mean = float((weights * logs).sum() / weights.sum())
    error = float(1 / math.sqrt(weights.sum()))
    metres_per_unit = math.exp(log_mean)

    result = {
        "metres_per_unit": metres_per_unit,
        "low": metres_per_unit * math.exp(-error),
        "high": metres_per_unit * math.exp(error),
        "relative_error": error,
        "camera_height_m": metres_per_unit * camera_height_units,
        "votes": [
            {
                **asdict(vote),
                "implied_camera_height_m": vote.metres_per_unit * camera_height_units,
                "ratio_to_result": vote.metres_per_unit / metres_per_unit,
            }
            for vote in everything
        ],
        "checks": {},
    }
    if ceiling_height_units is not None:
        metres = ceiling_height_units * metres_per_unit
        result["checks"]["ceiling_height_m"] = {
            "value": metres,
            "range": list(CEILING_RANGE_M),
            "ok": CEILING_RANGE_M[0] <= metres <= CEILING_RANGE_M[1],
        }
    return result


def ceiling_height(points, up, floor_offset, centres, camera_height, seed: int = 0):
    """Floor-to-ceiling distance (world units) or None: the highest horizontal surface
    above the cameras that is denser than the slabs beside it (`spacegen.floor`
    tolerances, in camera heights). Ceilings are often blank, so this is often None."""
    from .floor import INLIER_DISTANCE, MIN_CONTRAST, ransac_plane

    rng = np.random.default_rng(seed)
    heights = points @ up - floor_offset
    cut = np.percentile(centres @ up - floor_offset, 95) + 0.2 * camera_height
    remaining = np.flatnonzero(heights > cut)
    tolerance = INLIER_DISTANCE * camera_height
    found = []
    for _ in range(4):
        if len(remaining) < 50:
            break
        normal, offset, inliers = ransac_plane(points[remaining], up, tolerance, rng, 10.0)
        if normal is None or inliers.sum() < max(50, 0.05 * len(remaining)):
            break
        distance = points @ normal - offset
        sides = [np.sum(np.abs(distance - k * tolerance) < tolerance) for k in (-4, -3, 3, 4)]
        if inliers.sum() / max(1.0, float(np.mean(sides))) >= MIN_CONTRAST:
            found.append(float(np.median(points[remaining][inliers] @ up)) - floor_offset)
        remaining = remaining[~inliers]
    return max(found) if found else None
