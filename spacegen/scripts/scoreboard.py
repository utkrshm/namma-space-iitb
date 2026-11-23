"""One command that scores trained splats on image quality AND geometry, and compares arms.

    uv run --no-sync python scripts/scoreboard.py make-reference RUN ARM --out FILE [--keep 2,3]
    uv run --no-sync python scripts/scoreboard.py score RUN ARM [ARM ...] --out DIR
                                                   [--refs DIR] [--frame FILE] [--long-side 400]
    uv run --no-sync python scripts/scoreboard.py compare DIR BASE ARM [ARM ...]

``score`` writes ``DIR/<arm>/scoreboard.json`` (aggregates plus per-frame values), a few view
tiles, and rebuilds ``DIR/scoreboard.md``, ``DIR/scoreboard.csv`` and ``DIR/contact_sheet.jpg``
from every arm in DIR. It never writes into the run folder. ``compare`` runs a paired
per-frame comparison of every metric against BASE and prints better / worse / within noise.

Conventions. World units are those of the run's SfM (arbitrary scale). Depth is the z-depth
of gsplat's expected depth (``ED``, distance along the camera axis, in world units). Pixels use
integer pixel centres (u = x/z·fx + cx). Rendering is under ``torch.no_grad()`` at long side
``--long-side`` (default 400 px); metrics use only the plain splat pass (no reflection layer),
whose depth is the one the reflection layer keeps (`spacegen.splat.reflect`). Every view subset
and random draw is fixed (seeded per view), so a rerun gives the same numbers.

Held-out views are the arm's ``split == "val"`` cameras. Arms are comparable only when they
have the same held-out frames and poses, the same scene frame, the same mirror reference and
the same settings; otherwise the frame-dependent columns are marked n/a, or a comparison is
refused.

Metrics (per arm; "lower" / "higher" says which way is better):

Image (from the arm's ``metrics.json``; mean over held-out frames)
  psnr, psnr_cc (colour-corrected), ssim, lpips (lower), psnr_nb. Higher is better except lpips.

Depth against SfM points (``sfm_err``, ``sfm_p90``; lower)
  At the SfM points each held-out camera observes (cameras with ≥ 20), relative error
  |rendered depth − point z| / z, where alpha > 0.5. Median and 90th percentile pooled over
  all points. Independent of any depth network, but only textured surfaces, and the SfM
  points are also the alignment target of the depth priors (not independent of training).

Flatness (``flat_rms``, ``flat_p90``, ``normal_deg``, ``floor_tilt``; lower)
  Regions: Mask2Former (ADE20K) ``wall`` / ``floor`` / ``ceiling`` connected components over
  3 % of the image (labels cached by ``geometry_report.py``; a cache of another resolution is
  resized with nearest neighbour). In each region up to two planes are fitted to the
  back-projected rendered depth (RANSAC, `spacegen.planar.fit_planes`; the second only when it
  holds ≥ 20 % of the points, for a wall corner). The relative residual of a point is its
  distance to the nearest plane divided by its depth z. Points further than 5 % of z from the
  planes (doors, pictures) are outliers; a region with < 60 % inliers is dropped (counted in
  ``regions_dropped``).
  - ``flat_rms``: root mean square relative residual of the inliers of a region (0 = flat);
    pooled median over regions. ``flat_p90`` is the 90th percentile over regions.
  - ``normal_deg``: per region, the median angle (degrees) between the normal computed from
    the rendered depth (`spacegen.depth.depth_normals`, central differences) and the normal
    of the plane, on inlier pixels 2 px inside the region; pooled median over regions.
  - ``floor_tilt``: angle (degrees) between the first fitted plane of a floor region and the
    scene frame's up vector; median over floor regions. Depends on the frame.
  - ``bump_legacy``: ``geometry_report.py``'s old ``bump`` (one plane, median distance /
    median depth over all region points), to check agreement with older reports.

World-level flatness (``world_rms``, ``world_rms_area``, ``world_p90``, ``world_surfaces``,
``world_offset``, ``floor_world_rms``, ``floor_world_tilt``; ``*_train``; lower; needs the frame)
  Per-view flatness cannot see a wall that is flat in each view but offset or tilted between
  views. The planes fitted in each region (up to 1500 inlier points each) of every held-out view
  are moved into world space and grouped into physical surfaces without any reference: same
  kind, normals within 10° and the piece's median distance to the surface plane under 0.2 camera
  heights (greedy from the largest piece, surfaces refitted and pieces reassigned once;
  the run's depth/planar/planes.json is not used). One plane per surface is fitted to the
  pooled points (least squares, refitted on the points within 3 MAD, 4 rounds); surfaces seen in
  ≥ 3 views with ≥ 300 points count. Distances are in percent of the frame's camera height H
  (so they depend on the frame). ``world_rms``: RMS distance to the surface plane over all
  inlier points of all surfaces; ``world_rms_area``: mean of the per-surface RMS weighted by
  surface area (Σ z² of its points); ``world_p90``: 90th percentile of the distance;
  ``world_surfaces``: number of surfaces; ``world_offset``: median over surfaces of the standard
  deviation, over views, of each view's median signed offset from the plane; ``floor_world_rms``
  and ``floor_world_tilt`` (degrees between the largest floor plane and the frame's up). The
  per-frame value used by ``compare`` is each view's RMS against its surface planes. The
  ``*_train`` numbers repeat this for up to 24 evenly spaced training views. A surface whose
  views disagree by more than 0.2 H splits into two and then looks flat: check ``world_surfaces``.

Cross-view consistency (``cv_med``, ``cv_p90``; lower; needs no prior)
  For held-out view i and its neighbours j = i ± 3 and i ± 6 in capture order (cameras.json
  order; skipped past the ends and when the optical axes differ by more than 45°): every
  pixel of view i with alpha > 0.5 is back-projected with its rendered depth, projected into j
  and its z in j is compared with j's rendered depth there: |z − depth_j| / depth_j. Pixels are
  excluded when (a) outside j's image or behind it, (b) alpha_j ≤ 0.5, (c) within 3 × 3 pixels
  of a depth edge (max − min > 10 % of the depth) in i or j (resampling error, not geometry),
  (d) occluded: another pixel of view i projects onto the same pixel of j with a z more than
  5 % smaller (a z-buffer of view i's own surfaces; this uses no disagreement, so it does not
  hide inconsistency; an occluder outside view i's field of view stays included and inflates
  the p90). Pooled median and 90th percentile over all pairs (≤ 20000 random valid pixels per
  pair).

Off-path robustness (``holes``, ``holes_side``, ``floaters``; lower)
  Each held-out camera is moved to 6 poses: sideways left/right by ``--shift`` camera heights
  (default 0.3), up/down by ``--lift`` camera heights (0.15), and turned ±20° about the up
  axis in place. Camera height and up come from the scene frame. ``holes``: share of pixels
  with alpha < 0.5, mean over all poses and views (``holes_side``: the two sideways poses
  only, as ``geometry_report.py``'s ``holes``).
  ``floaters``: the unmoved render's depth is warped into the moved camera (z-buffer, nearest
  surface wins) and each moved pixel is compared with the median of the warped depth in its
  7 × 7 neighbourhood (only where ≥ 50 % of it is covered): a floater is a pixel with
  alpha > 0.5 whose depth is under 70 % of that median, i.e. a surface that appears from the
  new viewpoint but is not where the original view saw geometry. Share of tested pixels.
  Limits: a floater already visible in the unmoved view is warped consistently and not counted.

Mirrors (``mirror_at``, ``mirror_nearer``, ``mirror_beyond``; ``behind``)
  Scored against ONE reference per run, ``<refs>/<run>.json`` (see ``make-reference``): the
  format of ``scene.reflectors.json`` (``planes`` n·x + d = 0 with n towards the cameras,
  ``axes``, ``bounds``, ``tau``) plus per plane ``kinds`` (mirror, window, doorway), ``labels``
  (``checked`` after a human looked at it, else ``unchecked``) and ``notes``. For every
  held-out view where a reference mirror covers ≥ 2 % of the image (pixels whose ray meets the
  rectangle, 10 % margin), the rendered depth on those pixels against the plane's z-depth t
  along the ray gives three shares that sum to 1: ``mirror_at`` (|depth − t| < 5 % of t: the
  mirror is a surface), ``mirror_nearer`` (depth < 0.95 t: something stands in front of it, not
  an error) and ``mirror_beyond`` (depth > 1.05 t, or alpha < 0.5: the render sees a room or a
  hole behind the glass, the error). Shares are pooled over mirror pixels; the paired test uses
  per-frame shares. Windows and doorways are listed with the same shares for information.
  ``behind``: Gaussians that a training camera sees through a reference mirror
  (`spacegen.splat.carve.Carver.virtual`).

Model: ``gaussians``, and the arm's ``overrides.json``.

Noise (``compare``). Per metric a per-frame value is taken (per-frame mean for image metrics,
per-frame median for depth, flatness and consistency, per-frame share for holes, floaters and
mirrors); for the frames both arms have, the mean difference arm − base and its 95 % interval
come from a paired bootstrap (10000 resamples of the frames, seed 0). The verdict is "better"
or "worse" when the interval excludes 0 in that direction and the mean difference exceeds the
metric's noise floor (PSNR: 0.1 dB, the observed difference of two identical runs); otherwise
"within noise". The interval covers which frames were held out, not training randomness: it
does not replace repeated runs for a small effect.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mirror_report import mirror_hits

from spacegen.audit import _image_path
from spacegen.depth import depth_normals
from spacegen.planar import PLANAR, fit_planes
from spacegen.reflectors import SEGMENTER
from spacegen.reslice import run_solution
from spacegen.scene_frame import SceneFrame, estimate_frame
from spacegen.splat import load_cameras, load_ply, render_camera
from spacegen.splat.reflect import make_reflectors

REFS = Path(__file__).resolve().parent / "scoreboard_refs"
SETTINGS = {
    "long_side": 400,
    "shift": 0.3,
    "lift": 0.15,
    "yaw_degrees": 20.0,
    "neighbours": [3, 6],
    "alpha": 0.5,
    "min_region_share": 0.03,
    "outlier_share": 0.05,
    "min_inliers": 0.6,
    "mirror_min_share": 0.02,
    "mirror_tolerance": 0.05,
    "floater_ratio": 0.7,
    "cv_samples": 20000,
}
# key: (label, direction (+1 higher is better), noise floor, depends on the scene frame,
#       needs the mirror reference)
METRICS = {
    "psnr": ("PSNR", 1, 0.1, False, False),
    "psnr_cc": ("PSNR cc", 1, 0.1, False, False),
    "ssim": ("SSIM", 1, 0.0, False, False),
    "lpips": ("LPIPS", -1, 0.0, False, False),
    "psnr_nb": ("PSNR nb", 1, 0.1, False, False),
    "sfm_err": ("sfm err", -1, 0.0, False, False),
    "flat_rms": ("flat rms", -1, 0.0, False, False),
    "normal_deg": ("normal deg", -1, 0.0, False, False),
    "floor_tilt": ("floor tilt", -1, 0.0, True, False),
    "world_rms": ("world rms %H", -1, 0.0, True, False),
    "cv_med": ("cv med", -1, 0.0, False, False),
    "holes": ("holes", -1, 0.0, True, False),
    "floaters": ("floaters", -1, 0.0, True, False),
    "mirror_at": ("mirror at", 1, 0.0, False, True),
    "mirror_nearer": ("mirror nearer", 0, 0.0, False, True),
    "mirror_beyond": ("mirror beyond", -1, 0.0, False, True),
}
IMAGE_KEYS = ("psnr", "psnr_cc", "ssim", "lpips", "psnr_nb")


# ---------------------------------------------------------------- reference file


def reference_path(refs: Path, run: Path) -> Path:
    return refs / f"{run.name}.json"


def load_reference(path: Path | None, device) -> dict | None:
    """The reference as a dict of reflector tensors (`make_reflectors`) plus ``entries``
    (kind, label, note per plane) and a ``digest`` of the file; None without a file."""
    if path is None or not Path(path).exists():
        return None
    value = json.loads(Path(path).read_text())
    kinds = value.get("kinds", [])
    count = len(kinds)
    reference = make_reflectors(
        value["planes"] if count else [],
        value.get("tau", 0.05),
        device,
        value["axes"] if count else None,
        value["bounds"] if count else None,
        kinds,
        [kind == "mirror" for kind in kinds],
    )
    if count == 0:  # make_reflectors would build unbounded planes for an empty list
        reference["axes"] = reference["axes"].reshape(0, 2, 3)
        reference["bounds"] = reference["bounds"].reshape(0, 4)
    labels = value.get("labels", ["unchecked"] * count)
    notes = value.get("notes", [""] * count)
    reference["entries"] = [
        {"index": i, "kind": kinds[i], "label": labels[i], "note": notes[i]} for i in range(count)
    ]
    reference["digest"] = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
    reference["path"] = str(path)
    return reference


def make_reference(run: Path, arm: str, out: Path, keep, kinds, checked, source=None) -> dict:
    """Copy the planes of ``arm`` (RUN/exp/ARM/splat/scene.reflectors.json) into the
    reference format for a person to prune and edit. ``keep``: plane indices (default all);
    ``kinds``: {index: kind} overrides (default: "mirror" when the plane is opaque, else
    "window"); ``checked``: indices a person has looked at (the rest are "unchecked")."""
    folder = run if arm == "." else run / "exp" / arm
    path = source or folder / "splat" / "scene.reflectors.json"
    found = json.loads(Path(path).read_text())
    keep = list(range(len(found["planes"]))) if keep is None else list(keep)
    names = []
    for i in keep:
        default = "mirror" if found["opaque"][i] else "window"
        names.append(kinds.get(i, default))
    reference = {
        "run": run.name,
        "source": f"{run.name} arm {arm}, planes {keep} of {path}",
        "note": "n·x + d = 0 with n towards the cameras; world frame of the run's SfM. "
        "kinds: mirror | window | doorway; labels: checked (a person looked) | unchecked.",
        "tau": found["tau"],
        "planes": [found["planes"][i] for i in keep],
        "axes": [found["axes"][i] for i in keep],
        "bounds": [found["bounds"][i] for i in keep],
        "kinds": names,
        "labels": ["checked" if i in checked else "unchecked" for i in keep],
        "notes": [
            f"plane {i} of {arm} (detected kind {found['kinds'][i]})"
            + (f"; stored as {kinds[i]}" if i in kinds else "")
            for i in keep
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reference, indent=1) + "\n")
    return reference


# ---------------------------------------------------------------- geometry helpers


def small_camera(camera, long_side: int):
    scale = long_side / max(camera.width, camera.height)
    return camera.resized(round(camera.width * scale), round(camera.height * scale))


def render_depth(model, camera, blank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(depth [H,W], alpha [H,W])`` of the plain splat (flat colours skip the reflection
    pass; the depth is the same)."""
    _, depth, alpha, _ = render_camera(model, camera, colors=blank)
    return depth, alpha


def camera_rays(camera, device) -> torch.Tensor:
    """Rays (x/z, y/z, 1) [H,W,3] in the camera frame, integer pixel centres."""
    k = camera.intrinsics
    ys, xs = torch.meshgrid(
        torch.arange(camera.height, device=device, dtype=torch.float32),
        torch.arange(camera.width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack(
        ((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], torch.ones_like(xs)), -1
    ).float()


def reproject(depth: torch.Tensor, source, target):
    """Pixels of ``source`` (with ``depth``) seen from ``target``: ``(u, v, z)`` each [H,W],
    the pixel position (float) and z-depth in the target camera."""
    device = depth.device
    to_world = torch.tensor(source.camera_to_world, dtype=torch.float32, device=device)
    to_target = torch.tensor(target.world_to_camera, dtype=torch.float32, device=device)
    points = camera_rays(source, device) * depth[..., None]
    world = points @ to_world[:3, :3].T + to_world[:3, 3]
    local = world @ to_target[:3, :3].T + to_target[:3, 3]
    z = local[..., 2]
    k = target.intrinsics
    safe = z.clamp_min(1e-6)
    return local[..., 0] / safe * k[0, 0] + k[0, 2], local[..., 1] / safe * k[1, 1] + k[1, 2], z


def depth_edges(depth: torch.Tensor, alpha: torch.Tensor, relative: float = 0.1) -> torch.Tensor:
    """[H,W] bool: within 1 pixel of a depth edge (max − min over 3 × 3 > ``relative`` of the
    depth) or of an empty pixel."""
    pool = torch.nn.functional.max_pool2d
    solid = (alpha > SETTINGS["alpha"]) & (depth > 0)
    high = pool(torch.where(solid, depth, torch.zeros_like(depth))[None, None], 3, 1, 1)[0, 0]
    low = -pool(-torch.where(solid, depth, torch.full_like(depth, 1e9))[None, None], 3, 1, 1)[0, 0]
    near_empty = -pool(-solid.float()[None, None], 3, 1, 1)[0, 0] < 1
    return ((high - low) > relative * depth) | near_empty


def zbuffer(u, v, z, valid, shape) -> torch.Tensor:
    """[H,W] smallest z of the valid points landing on each target pixel (inf if none)."""
    height, width = shape
    ui, vi = u.round().long(), v.round().long()
    keep = valid & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height) & (z > 0)
    buffer = torch.full((height * width,), math.inf, device=z.device)
    buffer.scatter_reduce_(0, (vi * width + ui)[keep], z[keep], "amin")
    return buffer.reshape(height, width)


def view_consistency(depth_i, alpha_i, camera_i, depth_j, alpha_j, camera_j) -> torch.Tensor:
    """Relative disagreement |z − depth_j| / depth_j [M] over the valid pixels of view i
    warped into view j (valid = not outside, empty, at a depth edge, or occluded; see the
    module docstring)."""
    height, width = depth_j.shape
    u, v, z = reproject(depth_i, camera_i, camera_j)
    solid = (alpha_i > SETTINGS["alpha"]) & (depth_i > 0)
    ui, vi = u.round().long(), v.round().long()
    inside = (z > 0) & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui, vi = ui.clamp(0, width - 1), vi.clamp(0, height - 1)
    nearest = zbuffer(u, v, z, solid & inside, (height, width))
    occluded = z > nearest[vi, ui] * 1.05
    target = depth_j[vi, ui]
    edge_i = depth_edges(depth_i, alpha_i)
    edge_j = depth_edges(depth_j, alpha_j)[vi, ui]
    valid = (
        solid
        & inside
        & ~occluded
        & ~edge_i
        & ~edge_j
        & (alpha_j[vi, ui] > SETTINGS["alpha"])
        & (target > 0)
    )
    return ((z - target).abs() / target)[valid]


def floater_share(depth_moved, alpha_moved, depth_base, camera_base, camera_moved):
    """``(floaters, tested)`` pixel counts in the moved view (see the module docstring)."""
    height, width = depth_moved.shape
    solid = (alpha_moved > SETTINGS["alpha"]) & (depth_moved > 0)
    base_solid = depth_base > 0
    u, v, z = reproject(depth_base, camera_base, camera_moved)
    reference = zbuffer(u, v, z, base_solid, (height, width))
    reference = torch.where(torch.isfinite(reference), reference, torch.full_like(reference, 0.0))
    patches = torch.nn.functional.unfold(reference[None, None], 7, padding=3)[0]  # [49, H*W]
    present = patches > 0
    counts = present.sum(0)
    ordered = torch.where(present, patches, torch.full_like(patches, math.inf)).sort(0).values
    middle = ordered.gather(0, (counts // 2).clamp(max=48)[None].long())[0]
    tested = solid & (counts.reshape(height, width) >= 25)
    near = tested & (depth_moved < SETTINGS["floater_ratio"] * middle.reshape(height, width))
    return int(near.sum()), int(tested.sum())


def moved_cameras(camera, up: np.ndarray, height: float) -> dict:
    """The 6 off-path poses of ``camera`` (names: left, right, up, down, yaw_left, yaw_right)."""
    pose = camera.camera_to_world
    right = pose[:3, 0] - (pose[:3, 0] @ up) * up
    right /= max(np.linalg.norm(right), 1e-9)
    shift, lift = SETTINGS["shift"] * height, SETTINGS["lift"] * height
    offsets = {
        "left": -shift * right,
        "right": shift * right,
        "up": lift * up,
        "down": -lift * up,
    }
    poses = {}
    for name, offset in offsets.items():
        moved = pose.copy()
        moved[:3, 3] += offset
        poses[name] = moved
    for name, sign in (("yaw_left", 1), ("yaw_right", -1)):
        angle = math.radians(SETTINGS["yaw_degrees"]) * sign
        cross = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
        rotation = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
        moved = pose.copy()
        moved[:3, :3] = rotation @ pose[:3, :3]
        poses[name] = moved
    return {name: camera.moved(np.linalg.inv(moved)) for name, moved in poses.items()}


# ---------------------------------------------------------------- flatness


def region_flatness(depth, alpha, labels, kinds, k, normals, to_world, up, rng) -> list[dict]:
    """Flatness of every wall / floor / ceiling region (definitions in the module docstring).

    ``depth``, ``alpha``: [H,W]; ``labels``: [H,W] class ids; ``kinds``: {id: "wall" | ...};
    ``k``: intrinsics; ``normals``: [H,W,3] from the rendered depth (camera frame);
    ``to_world``: camera-to-world rotation; ``up``: world up. One record per region.
    """
    rows, columns = depth.shape
    ys, xs = np.mgrid[0:rows, 0:columns]
    rays = np.stack(((xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones(depth.shape)), -1)
    records = []
    for label, kind in kinds.items():
        count, parts = cv2.connectedComponents((labels == label).astype(np.uint8))
        for part in range(1, count):
            region = (parts == part) & (alpha > SETTINGS["alpha"]) & (depth > 0)
            if region.mean() < SETTINGS["min_region_share"]:
                continue
            row_index, column_index = np.nonzero(region)
            z = depth[region]
            points = rays[region] * z[:, None]
            found = fit_planes(points, 0.01, rng, planes=2)
            if not found:
                continue
            kept = [found[0]] + [f for f in found[1:] if f[2].sum() >= 0.2 * len(points)]
            normal, offset, _ = found[0]
            record = {
                "kind": kind,
                "bump_legacy": float(np.median(np.abs(points @ normal + offset)) / np.median(z)),
            }
            residual = np.stack([np.abs(points @ n + d) for n, d, _ in kept]) / z
            nearest = residual.argmin(0)
            best = residual.min(0)
            inlier = best < SETTINGS["outlier_share"]
            record["inliers"] = float(inlier.mean())
            record["dropped"] = bool(inlier.mean() < SETTINGS["min_inliers"])
            if not record["dropped"]:
                record["rms"] = float(np.sqrt(np.mean(best[inlier] ** 2)))
                inner = cv2.erode(region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                pick = inlier & inner[row_index, column_index]
                if pick.sum() >= 20:
                    planes = np.stack([n for n, _, _ in kept])
                    dots = np.abs(
                        (normals[row_index[pick], column_index[pick]] * planes[nearest[pick]]).sum(
                            -1
                        )
                    )
                    record["normal_deg"] = float(np.median(np.degrees(np.arccos(dots.clip(0, 1)))))
                if kind == "floor":
                    tilt = abs(float((to_world @ normal) @ up))
                    record["tilt_deg"] = float(np.degrees(np.arccos(min(1.0, tilt))))
                # Points of each fitted plane (camera frame), for the world-level metric.
                record["pieces"] = []
                for number, (n, d, _) in enumerate(kept):
                    chosen = inlier & (nearest == number)
                    if chosen.sum() < 100:
                        continue
                    sample = np.flatnonzero(chosen)
                    if len(sample) > WORLD_POINTS:
                        sample = rng.choice(sample, WORLD_POINTS, replace=False)
                    record["pieces"].append(
                        {"kind": kind, "normal": n, "offset": d, "points": points[sample]}
                    )
            records.append(record)
    return records


# ---------------------------------------------------------------- world-level flatness

WORLD_POINTS = 1500  # points kept per fitted plane of a region
WORLD_ANGLE = 10.0  # degrees: planes of one surface differ by less than this
WORLD_TRAIN_VIEWS = 24  # evenly spaced training views for the second world number
WORLD_OFFSET = 0.2  # camera heights: and the median distance of their points to it is under this


def world_pieces(records, camera, view) -> list[dict]:
    """The fitted planes of one view's regions in world coordinates: ``{kind, view, normal,
    offset (n·x + d = 0), points [M,3], weight [M]}`` (weight = z², the area of a pixel)."""
    to_world = camera.camera_to_world
    pieces = []
    for record in records:
        for piece in record.get("pieces", []):
            normal = to_world[:3, :3] @ piece["normal"]
            local = piece["points"]
            pieces.append(
                {
                    "kind": piece["kind"],
                    "view": view,
                    "normal": normal,
                    "offset": float(piece["offset"] - normal @ to_world[:3, 3]),
                    "points": local @ to_world[:3, :3].T + to_world[:3, 3],
                    "weight": local[:, 2] ** 2,
                }
            )
    return pieces


def robust_plane(points: np.ndarray, normal: np.ndarray, offset: float, height: float):
    """Least-squares plane through the points near ``(normal, offset)``, refitted four times
    on the points within 3 robust standard deviations (MAD) of it. Returns
    ``(normal, offset, inlier mask)`` or None when fewer than 50 points are near."""
    keep = np.abs(points @ normal + offset) < 0.1 * height
    for _ in range(4):
        chosen = points[keep]
        if len(chosen) < 50:
            return None
        centre = chosen.mean(0)
        axes = np.linalg.svd(chosen - centre, full_matrices=False)[2]
        normal = axes[2] * np.sign(axes[2] @ normal)
        offset = float(-normal @ centre)
        residual = points @ normal + offset
        mad = np.median(np.abs(residual[keep] - np.median(residual[keep]))) * 1.4826
        keep = np.abs(residual) < max(3 * mad, 1e-4 * height)
    return normal, offset, keep


def cluster_surfaces(pieces: list[dict], height: float) -> list[dict]:
    """Group per-view planes that are the same physical surface: same kind, normals within
    ``WORLD_ANGLE`` degrees and the piece's median distance to the surface plane under
    ``WORLD_OFFSET`` camera heights. Greedy from the largest piece, then the surfaces are
    refitted (robustly, on all their points) and every piece reassigned once. Returns
    ``[{kind, normal, offset, members: [piece indices]}]``."""
    order = sorted(range(len(pieces)), key=lambda i: -len(pieces[i]["points"]))
    surfaces: list[dict] = []
    for _ in range(2):
        for surface in surfaces:
            surface["members"] = []
        for i in order:
            piece, best = pieces[i], None
            for surface in surfaces:
                if surface["kind"] != piece["kind"]:
                    continue
                cosine = min(1.0, abs(float(piece["normal"] @ surface["normal"])))
                if math.degrees(math.acos(cosine)) > WORLD_ANGLE:
                    continue
                distance = float(
                    np.median(np.abs(piece["points"] @ surface["normal"] + surface["offset"]))
                )
                if distance < WORLD_OFFSET * height and (best is None or distance < best[0]):
                    best = (distance, surface)
            if best is None:
                surfaces.append(
                    {
                        "kind": piece["kind"],
                        "normal": piece["normal"],
                        "offset": piece["offset"],
                        "members": [i],
                    }
                )
            else:
                best[1]["members"].append(i)
        for surface in surfaces:
            if len(surface["members"]) < 1:
                continue
            points = np.concatenate([pieces[i]["points"] for i in surface["members"]])
            fit = robust_plane(points, surface["normal"], surface["offset"], height)
            if fit is not None:
                surface["normal"], surface["offset"] = fit[0], fit[1]
        surfaces = [s for s in surfaces if s["members"]]
    return surfaces


def world_flatness(pieces: list[dict], height: float, up: np.ndarray) -> dict:
    """World-level flatness of the pooled planes (module docstring). Returns the summary
    (percent of camera height) and ``per_view``: {view: RMS of that view's inliers}."""
    surfaces = cluster_surfaces(pieces, height)
    rows, per_view, offsets = [], {}, []
    squares, weights, absolute = [], [], []
    for surface in surfaces:
        members = surface["members"]
        views = {pieces[i]["view"] for i in members}
        points = np.concatenate([pieces[i]["points"] for i in members])
        if len(views) < 3 or len(points) < 300:
            continue
        fit = robust_plane(points, surface["normal"], surface["offset"], height)
        if fit is None:
            continue
        normal, offset, keep = fit
        weight = np.concatenate([pieces[i]["weight"] for i in members])
        residual = (points @ normal + offset) / height * 100
        squares.append(residual[keep] ** 2)
        weights.append(weight[keep])
        absolute.append(np.abs(residual[keep]))
        medians = []
        start = 0
        for i in members:
            count = len(pieces[i]["points"])
            piece_keep = keep[start : start + count]
            piece_residual = residual[start : start + count]
            start += count
            if piece_keep.sum():
                total = per_view.setdefault(pieces[i]["view"], [0.0, 0])
                total[0] += float((piece_residual[piece_keep] ** 2).sum())
                total[1] += int(piece_keep.sum())
                medians.append(float(np.median(piece_residual[piece_keep])))
        offsets.append(float(np.std(medians)))
        rows.append(
            {
                "kind": surface["kind"],
                "views": len(views),
                "points": int(keep.sum()),
                "rms": float(np.sqrt(np.mean(residual[keep] ** 2))),
                "area": float(weight[keep].sum()),
                "tilt": float(np.degrees(np.arccos(min(1.0, abs(float(normal @ up)))))),
                "inliers": float(keep.mean()),
            }
        )
    summary = {"world_surfaces": len(rows)}
    if rows:
        square, weight, absolute = (np.concatenate(x) for x in (squares, weights, absolute))
        areas = np.array([r["area"] for r in rows])
        summary.update(
            world_rms=float(np.sqrt(square.mean())),
            world_rms_area=float(
                sum(r["rms"] * a for r, a in zip(rows, areas, strict=True)) / areas.sum()
            ),
            world_p90=float(np.percentile(absolute, 90)),
            world_offset=float(np.median(offsets)),
            world_inliers=float(np.mean([r["inliers"] for r in rows])),
        )
        floors = [r for r in rows if r["kind"] == "floor"]
        if floors:
            floor = max(floors, key=lambda r: r["points"])
            summary.update(floor_world_rms=floor["rms"], floor_world_tilt=floor["tilt"])
    return {
        "summary": summary,
        "per_view": {v: math.sqrt(a / b) for v, (a, b) in per_view.items()},
        "surfaces": rows,
    }


# ---------------------------------------------------------------- mirrors


def mirror_classes(camera, depth, alpha, reference, device) -> list[dict]:
    """For every reference entry whose rectangle covers pixels: ``{entry, share, at, nearer,
    beyond, empty, classes [H,W] int8}`` (classes: 0 outside, 1 at the plane, 2 nearer,
    3 beyond). The module docstring has the definitions."""
    results = []
    tolerance = SETTINGS["mirror_tolerance"]
    for entry in reference["entries"]:
        mask, plane_depth = mirror_hits(camera, reference, entry["index"], device)
        share = float(mask.float().mean())
        if share == 0:
            continue
        relative = (depth - plane_depth) / plane_depth.clamp_min(1e-9)
        empty = alpha < SETTINGS["alpha"]
        at = ~empty & (relative.abs() < tolerance)
        nearer = ~empty & (relative < -tolerance)
        beyond = empty | (relative > tolerance)
        classes = torch.zeros(depth.shape, dtype=torch.int8, device=device)
        classes[mask & at] = 1
        classes[mask & nearer] = 2
        classes[mask & beyond] = 3
        results.append(
            {
                "entry": entry,
                "share": share,
                "at": int((mask & at).sum()),
                "nearer": int((mask & nearer).sum()),
                "beyond": int((mask & beyond).sum()),
                "empty": int((mask & empty).sum()),
                "classes": classes,
            }
        )
    return results


# ---------------------------------------------------------------- statistics


def paired_bootstrap(base, other, direction=-1, floor=0.0, seed=0, resamples=10000) -> dict:
    """Paired bootstrap of the mean of ``other − base`` over frames (arrays of equal length,
    NaN pairs dropped). The verdict says better / worse / within noise (module docstring)."""
    base, other = np.asarray(base, float), np.asarray(other, float)
    keep = np.isfinite(base) & np.isfinite(other)
    difference = (other - base)[keep]
    count = len(difference)
    if count < 2:
        return {"n": count, "mean": None, "low": None, "high": None, "verdict": "no data"}
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, count, (resamples, count))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    mean = float(difference.mean())
    verdict = "within noise"
    if direction != 0 and abs(mean) >= floor:
        if low > 0 or high < 0:
            verdict = "better" if (mean > 0) == (direction > 0) else "worse"
    elif direction == 0 and (low > 0 or high < 0) and abs(mean) >= floor:
        verdict = "changed"
    if count < 5 and verdict != "within noise":
        verdict += " (n<5)"
    return {
        "n": count,
        "mean": mean,
        "low": float(low),
        "high": float(high),
        "verdict": verdict,
    }


def percentile(values, q):
    values = np.asarray(values, float)
    return float(np.percentile(values, q)) if len(values) else None


def median(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else None


def mean(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------- scoring one arm


class Context:
    """What every arm of one run shares: solution, frame, reference, labels, settings."""

    def __init__(self, run: Path, out: Path, refs: Path, frame_path: Path | None, device):
        self.run, self.out, self.device = run, out, device
        self.solution = run_solution(run)
        self.by_name = {p.stem: i for i, p in enumerate(self.solution.image_paths)}
        self.observed: list[list[int]] = [[] for _ in self.solution.cameras]
        for point, views in enumerate(self.solution.point_views):
            for view in views:
                self.observed[view].append(point)
        chosen = frame_path or (
            run / "scene_frame.json" if (run / "scene_frame.json").exists() else None
        )
        if chosen is not None:
            self.frame = SceneFrame.load(chosen)
            self.frame_source = str(chosen)
        else:
            self.frame = estimate_frame(self.solution.cameras, self.solution.points)
            self.frame_source = "estimated from the run's SfM (the run has no scene_frame.json)"
        self.reference = load_reference(reference_path(refs, run), device)
        self.label_dirs = [run / "exp" / "geometry_labels", out / "geometry_labels"]
        self.segmenter = None
        self.kinds = None

    def frame_record(self) -> dict:
        return {
            "source": self.frame_source,
            "camera_height": float(self.frame.camera_height),
            "up": [float(x) for x in self.frame.up],
            "floor_found": bool(self.frame.floor_found),
        }

    def label_kinds(self) -> dict[int, str]:
        if self.kinds is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(SEGMENTER)
            names = {int(i): n.split(",")[0].strip() for i, n in config.id2label.items()}
            self.kinds = {i: n for i, n in names.items() if n in PLANAR}
        return self.kinds

    def labels(self, camera) -> np.ndarray:
        """Wall / floor / ceiling labels of the photo at ``camera``'s size: an exact cache
        file, else a cached one of another size (nearest neighbour), else computed into
        ``OUT/geometry_labels`` (the run's cache is only read)."""
        from geometry_report import Segmenter

        stem = Path(camera.name).stem
        size = (camera.height, camera.width)
        for folder in self.label_dirs:
            exact = folder / f"{stem}_{size[0]}x{size[1]}.npy"
            if exact.exists():
                return np.load(exact)
        for folder in self.label_dirs:
            for other in sorted(folder.glob(f"{stem}_*.npy")) if folder.exists() else []:
                labels = np.load(other).astype(np.int16)
                return cv2.resize(labels, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
        self.segmenter = self.segmenter or Segmenter(self.device)
        labels = self.segmenter.labels(_image_path(self.run, camera.name), *size)
        self.label_dirs[1].mkdir(parents=True, exist_ok=True)
        np.save(self.label_dirs[1] / f"{stem}_{size[0]}x{size[1]}.npy", labels.astype(np.int16))
        return labels


def normal_image(depth: torch.Tensor, k: np.ndarray) -> np.ndarray:
    normals = depth_normals(depth, torch.tensor(k, dtype=depth.dtype, device=depth.device))
    return np.ascontiguousarray(
        ((normals * 0.5 + 0.5).clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1]
    )


def to_uint8(image: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray((image.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1])


def depth_colour(depth: torch.Tensor) -> np.ndarray:
    values = depth.cpu().numpy()
    low, high = np.percentile(values, [2, 98])
    scaled = ((values - low) / max(high - low, 1e-9)).clip(0, 1)
    return cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def overlay(rgb: np.ndarray, classes: list[torch.Tensor]) -> np.ndarray:
    """Tint mirror pixels: green = at the plane, yellow = something nearer, red = beyond."""
    image = rgb.copy()
    colours = {1: (0, 200, 0), 2: (0, 220, 220), 3: (0, 0, 255)}
    for grid in classes:
        grid = grid.cpu().numpy()
        for value, colour in colours.items():
            mask = grid == value
            image[mask] = (0.5 * image[mask] + 0.5 * np.array(colour)).astype(np.uint8)
    return image


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    tile = np.ascontiguousarray(tile)
    cv2.putText(tile, text, (6, 20), 0, 0.6, (0, 0, 0), 4)
    cv2.putText(tile, text, (6, 20), 0, 0.6, (255, 255, 255), 2)
    return tile


@torch.no_grad()
def score_arm(ctx: Context, arm: str, device) -> tuple[dict, dict]:
    run = ctx.run
    folder = run if arm == "." else run / "exp" / arm
    model = load_ply(folder / "splat" / "scene.ply", device)
    cameras, splits = load_cameras(folder / "splat" / "cameras.json")
    val = [i for i, s in enumerate(splits) if s == "val"]
    train = [i for i, s in enumerate(splits) if s == "train"]
    metrics = json.loads((folder / "splat" / "evaluation" / "val" / "metrics.json").read_text())
    by_frame = {Path(f["name"]).stem: f for f in metrics["frames"]}
    stems = [Path(cameras[i].name).stem for i in val]
    if set(stems) != set(by_frame):
        sys.exit(f"{arm}: held-out cameras and metrics.json frames differ")

    up = np.asarray(ctx.frame.up, float)
    height = float(ctx.frame.camera_height)
    blank = torch.zeros((model.count, 3), device=device)
    reference = ctx.reference
    mirror_entries = [
        e for e in (reference["entries"] if reference else []) if e["kind"] == "mirror"
    ]
    per_frame = {key: {} for key in METRICS}
    pooled = {"sfm": [], "flat": [], "normal": [], "tilt": [], "cv": [], "bump": []}
    world = []
    dropped = kept = 0
    mirror_totals = {"at": 0, "nearer": 0, "beyond": 0, "empty": 0}
    entry_totals = {
        e["index"]: {"at": 0, "nearer": 0, "beyond": 0, "views": 0}
        for e in (reference or {}).get("entries", [])
    }
    off_path = {"holes": [], "holes_side": [], "floaters": [0, 0]}

    # Which held-out views to draw: three spread out, and the one showing most mirror.
    samples = val[:: max(1, len(val) // 3)][:3]
    shown = {}
    if reference and reference["entries"]:
        for index in val:
            small = small_camera(cameras[index], SETTINGS["long_side"])
            shown[index] = max(
                (
                    float(mirror_hits(small, reference, e["index"], device)[0].float().mean())
                    for e in reference["entries"]
                    if e["kind"] == "mirror"
                ),
                default=0.0,
            )
        best = max(shown, key=shown.get, default=None)
        if best is not None and shown[best] >= SETTINGS["mirror_min_share"] and best not in samples:
            samples.append(best)
    tiles = {}

    for index in val:
        camera = small_camera(cameras[index], SETTINGS["long_side"])
        stem = Path(camera.name).stem
        rng = np.random.default_rng(1000 + index)
        depth, alpha = render_depth(model, camera, blank)
        depth_np, alpha_np = depth.cpu().numpy(), alpha.cpu().numpy()
        k = camera.intrinsics

        # Depth against the SfM points this camera observes.
        if stem in ctx.by_name and len(ctx.observed[ctx.by_name[stem]]) >= 20:
            points = ctx.solution.points[ctx.observed[ctx.by_name[stem]]]
            local = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
            local = local[local[:, 2] > 0]
            u = np.round(local[:, 0] / local[:, 2] * k[0, 0] + k[0, 2]).astype(int)
            v = np.round(local[:, 1] / local[:, 2] * k[1, 1] + k[1, 2]).astype(int)
            inside = (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
            z, found = local[inside, 2], depth_np[v[inside], u[inside]]
            valid = (found > 0) & (alpha_np[v[inside], u[inside]] > SETTINGS["alpha"])
            errors = np.abs(found[valid] - z[valid]) / z[valid]
            pooled["sfm"].append(errors)
            per_frame["sfm_err"][stem] = float(np.median(errors)) if len(errors) else None

        # Flatness of walls, floors and ceilings.
        normals = depth_normals(depth, torch.tensor(k, dtype=depth.dtype, device=device))
        regions = region_flatness(
            depth_np,
            alpha_np,
            ctx.labels(camera),
            ctx.label_kinds(),
            k,
            normals.cpu().numpy(),
            camera.camera_to_world[:3, :3],
            up,
            rng,
        )
        dropped += sum(r["dropped"] for r in regions)
        kept += sum(not r["dropped"] for r in regions)
        pooled["bump"] += [r["bump_legacy"] for r in regions]
        world += world_pieces([r for r in regions if not r["dropped"]], camera, stem)
        pooled["flat"] += [r["rms"] for r in regions if "rms" in r]
        pooled["normal"] += [r["normal_deg"] for r in regions if "normal_deg" in r]
        pooled["tilt"] += [r["tilt_deg"] for r in regions if "tilt_deg" in r]
        per_frame["flat_rms"][stem] = median([r.get("rms") for r in regions])
        per_frame["normal_deg"][stem] = median([r.get("normal_deg") for r in regions])
        per_frame["floor_tilt"][stem] = median([r.get("tilt_deg") for r in regions])

        # Cross-view consistency with neighbours in capture order.
        samples_i = []
        for offset in SETTINGS["neighbours"]:
            for sign in (-1, 1):
                j = index + sign * offset
                if not 0 <= j < len(cameras):
                    continue
                other = small_camera(cameras[j], SETTINGS["long_side"])
                if float(camera.camera_to_world[:3, 2] @ other.camera_to_world[:3, 2]) < math.cos(
                    math.radians(45)
                ):
                    continue
                depth_j, alpha_j = render_depth(model, other, blank)
                relative = view_consistency(depth, alpha, camera, depth_j, alpha_j, other)
                relative = relative.cpu().numpy()
                if len(relative) > SETTINGS["cv_samples"]:
                    relative = rng.choice(relative, SETTINGS["cv_samples"], replace=False)
                samples_i.append(relative)
        if samples_i:
            both = np.concatenate(samples_i)
            pooled["cv"].append(both)
            per_frame["cv_med"][stem] = float(np.median(both)) if len(both) else None

        # Off-path robustness.
        holes, side, floaters, tested = [], [], 0, 0
        stepped = {}
        for name, moved in moved_cameras(camera, up, height).items():
            depth_m, alpha_m = render_depth(model, moved, blank)
            share = float((alpha_m < SETTINGS["alpha"]).float().mean())
            holes.append(share)
            if name in ("left", "right"):
                side.append(share)
            count, total = floater_share(depth_m, alpha_m, depth, camera, moved)
            floaters, tested = floaters + count, tested + total
            stepped[name] = moved
        off_path["holes"] += holes
        off_path["holes_side"] += side
        off_path["floaters"][0] += floaters
        off_path["floaters"][1] += tested
        per_frame["holes"][stem] = float(np.mean(holes))
        per_frame["floaters"][stem] = floaters / tested if tested else None

        # Mirrors against the reference.
        classes = []
        if reference and reference["entries"]:
            found = mirror_classes(camera, depth, alpha, reference, device)
            counted = [
                r
                for r in found
                if r["share"] >= SETTINGS["mirror_min_share"] and r["entry"]["kind"] == "mirror"
            ]
            for result in found:
                if result["share"] >= SETTINGS["mirror_min_share"]:
                    classes.append(result["classes"])
                    totals = entry_totals[result["entry"]["index"]]
                    totals["views"] += 1
                    for key in ("at", "nearer", "beyond"):
                        totals[key] += result[key]
            if counted:
                total = sum(r["at"] + r["nearer"] + r["beyond"] for r in counted)
                for key in ("at", "nearer", "beyond", "empty"):
                    mirror_totals[key] += sum(r[key] for r in counted)
                for key in ("at", "nearer", "beyond"):
                    per_frame[f"mirror_{key}"][stem] = sum(r[key] for r in counted) / total

        # Tiles for the contact sheet.
        if index in samples:
            rgb = to_uint8(render_camera(model, camera)[0])
            if index in shown and shown[index] >= SETTINGS["mirror_min_share"] and classes:
                left, right = overlay(rgb, classes), depth_colour(depth)
            else:
                moved = render_camera(model, stepped["left"])[0]
                left, right = normal_image(depth, k), to_uint8(moved)
            tiles[index] = (stem, left, right)

    # World-level flatness: held-out views, and a fixed subset of training views.
    flat_world = world_flatness(world, height, up)
    for stem, value in flat_world["per_view"].items():
        per_frame["world_rms"][stem] = value
    train_world = {}
    if train:
        step = max(1, len(train) // WORLD_TRAIN_VIEWS)
        pieces = []
        for index in train[::step][:WORLD_TRAIN_VIEWS]:
            camera = small_camera(cameras[index], SETTINGS["long_side"])
            depth, alpha = render_depth(model, camera, blank)
            normals = depth_normals(
                depth, torch.tensor(camera.intrinsics, dtype=depth.dtype, device=device)
            )
            regions = region_flatness(
                depth.cpu().numpy(),
                alpha.cpu().numpy(),
                ctx.labels(camera),
                ctx.label_kinds(),
                camera.intrinsics,
                normals.cpu().numpy(),
                camera.camera_to_world[:3, :3],
                up,
                np.random.default_rng(5000 + index),
            )
            pieces += world_pieces(
                [r for r in regions if not r["dropped"]], camera, Path(camera.name).stem
            )
        train_world = world_flatness(pieces, height, up)["summary"]

    # Aggregate.
    for key in IMAGE_KEYS:
        for stem, frame in by_frame.items():
            if key in frame:
                per_frame[key][stem] = float(frame[key])
    sfm = np.concatenate(pooled["sfm"]) if pooled["sfm"] else np.zeros(0)
    cv_all = np.concatenate(pooled["cv"]) if pooled["cv"] else np.zeros(0)
    mirror_pixels = sum(mirror_totals[k] for k in ("at", "nearer", "beyond"))
    behind = None
    if mirror_entries:
        from spacegen.splat.carve import Carver

        mirrors_only = _subset(reference, [e["index"] for e in mirror_entries])
        behind = int(Carver(mirrors_only, cameras, train, device).virtual(model).sum())
    summary = {key: mean(list(per_frame[key].values())) for key in IMAGE_KEYS if per_frame[key]}
    summary.update(
        sfm_err=percentile(sfm, 50),
        sfm_p90=percentile(sfm, 90),
        flat_rms=percentile(pooled["flat"], 50),
        flat_p90=percentile(pooled["flat"], 90),
        normal_deg=percentile(pooled["normal"], 50),
        floor_tilt=percentile(pooled["tilt"], 50),
        bump_legacy=percentile(pooled["bump"], 50),
        regions=kept,
        regions_dropped=dropped,
        cv_med=percentile(cv_all, 50),
        cv_p90=percentile(cv_all, 90),
        holes=mean(off_path["holes"]),
        holes_side=mean(off_path["holes_side"]),
        floaters=off_path["floaters"][0] / off_path["floaters"][1]
        if off_path["floaters"][1]
        else None,
        mirror_views=len(per_frame["mirror_at"]),
        mirror_at=mirror_totals["at"] / mirror_pixels if mirror_pixels else None,
        mirror_nearer=mirror_totals["nearer"] / mirror_pixels if mirror_pixels else None,
        mirror_beyond=mirror_totals["beyond"] / mirror_pixels if mirror_pixels else None,
        mirror_empty=mirror_totals["empty"] / mirror_pixels if mirror_pixels else None,
        behind=behind,
        gaussians=int(model.count),
        **flat_world["summary"],
        **{f"{k}_train": v for k, v in train_world.items()},
    )
    overrides = folder / "overrides.json"
    result = {
        "run": run.name,
        "arm": arm,
        "settings": SETTINGS,
        "frame": ctx.frame_record(),
        "reference": {
            "path": reference["path"],
            "digest": reference["digest"],
            "entries": [{**e, **entry_totals[e["index"]]} for e in reference["entries"]],
        }
        if reference
        else None,
        "overrides": json.loads(overrides.read_text()) if overrides.exists() else None,
        "frames": stems,
        "val_cameras": {
            Path(cameras[i].name).stem: np.round(cameras[i].world_to_camera[:3], 6).ravel().tolist()
            for i in val
        },
        "summary": summary,
        "per_frame": per_frame,
        "world_surfaces": flat_world["surfaces"],
    }
    del model
    torch.cuda.empty_cache()
    return result, tiles


def _subset(reference: dict, indices: list[int]) -> dict:
    keep = torch.tensor(indices, dtype=torch.long, device=reference["planes"].device)
    return {
        "planes": reference["planes"][keep],
        "axes": reference["axes"][keep],
        "bounds": reference["bounds"][keep],
        "opaque": reference["opaque"][keep],
        "f0": reference["f0"][keep],
        "tau": reference["tau"],
        "kinds": [reference["kinds"][i] for i in indices],
    }


# ---------------------------------------------------------------- output


def clean(value):
    """JSON-safe copy (NaN and inf become null)."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, float | np.floating):
        return float(value) if math.isfinite(value) else None
    return value


COLUMNS = [
    ("psnr", "PSNR", "{:.2f}"),
    ("psnr_cc", "PSNR cc", "{:.2f}"),
    ("ssim", "SSIM", "{:.3f}"),
    ("lpips", "LPIPS", "{:.3f}"),
    ("sfm_err", "sfm err", "{:.4f}"),
    ("sfm_p90", "sfm p90", "{:.3f}"),
    ("flat_rms", "flat rms", "{:.4f}"),
    ("flat_p90", "flat p90", "{:.4f}"),
    ("normal_deg", "normal deg", "{:.1f}"),
    ("floor_tilt", "floor tilt", "{:.1f}"),
    ("world_rms", "world rms %H", "{:.2f}"),
    ("world_rms_area", "world rms area", "{:.2f}"),
    ("world_p90", "world p90", "{:.2f}"),
    ("world_surfaces", "surfaces", "{}"),
    ("world_offset", "view offset %H", "{:.2f}"),
    ("floor_world_rms", "floor world rms", "{:.2f}"),
    ("floor_world_tilt", "floor world tilt", "{:.1f}"),
    ("world_rms_train", "world rms train", "{:.2f}"),
    ("bump_legacy", "bump (old)", "{:.4f}"),
    ("cv_med", "cv med", "{:.4f}"),
    ("cv_p90", "cv p90", "{:.3f}"),
    ("holes", "holes", "{:.4f}"),
    ("holes_side", "holes side", "{:.4f}"),
    ("floaters", "floaters", "{:.4f}"),
    ("mirror_at", "mirror at", "{:.3f}"),
    ("mirror_nearer", "mirror nearer", "{:.3f}"),
    ("mirror_beyond", "mirror beyond", "{:.3f}"),
    ("mirror_views", "mirror views", "{}"),
    ("behind", "behind", "{}"),
    ("gaussians", "Gaussians", "{}"),
]


def load_arms(out: Path, order: list[str] | None = None) -> dict[str, dict]:
    found = {p.parent.name: json.loads(p.read_text()) for p in out.glob("*/scoreboard.json")}
    order = list(dict.fromkeys(order or []))
    names = [n for n in order if n in found] + sorted(n for n in found if n not in order)
    return {n: found[n] for n in names}


def write_tables(out: Path, arms: dict[str, dict]) -> str:
    rows = []
    for arm, result in arms.items():
        summary = result["summary"]
        row = {"arm": arm}
        for key, _, template in COLUMNS:
            value = summary.get(key)
            row[key] = template.format(value) if value is not None else "n/a"
        row["settings"] = " ".join((result["overrides"] or {}).get("set", [])) or "default"
        row["frame"] = f"H={result['frame']['camera_height']:.3f}"
        row["frames"] = str(len(result["frames"]))
        rows.append(row)
    names = ["arm", "settings", "frames", *[k for k, _, _ in COLUMNS], "frame"]
    with open(out / "scoreboard.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    labels = {"arm": "arm", "settings": "settings", "frames": "frames", "frame": "frame"}
    labels.update({k: lab for k, lab, _ in COLUMNS})
    lines = ["| " + " | ".join(labels[n] for n in names) + " |", "|" + "---|" * len(names)]
    lines += ["| " + " | ".join(r[n] for n in names) + " |" for r in rows]
    first = next(iter(arms.values()))
    header = [
        f"# Scoreboard: {first['run']}",
        "",
        f"- frame (camera height in world units, used for stepped views): "
        f"{first['frame']['source']}",
        f"- mirror reference: {first['reference']['path'] if first['reference'] else 'none'}",
        f"- settings: {json.dumps(first['settings'])}",
        "",
    ]
    text = "\n".join([*header, *lines]) + "\n"
    (out / "scoreboard.md").write_text(text)
    return text


def save_tiles(out: Path, arm: str, tiles: dict, ctx: Context) -> None:
    folder = out / arm / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jpg"):
        old.unlink()
    (out / "photos").mkdir(exist_ok=True)
    for number, (_, (stem, left, right)) in enumerate(sorted(tiles.items())):
        panel = np.hstack(
            [cv2.resize(t, (300, round(300 * t.shape[0] / t.shape[1]))) for t in (left, right)]
        )
        cv2.imwrite(str(folder / f"{number}_{stem}.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 85])
        photo_path = out / "photos" / f"{number}_{stem}.jpg"
        if not photo_path.exists():
            try:
                photo = cv2.imread(str(_image_path(ctx.run, f"{stem}.jpg")))
                photo = cv2.resize(photo, (300, round(300 * photo.shape[0] / photo.shape[1])))
            except (FileNotFoundError, cv2.error, AttributeError):
                photo = np.full_like(panel[:, :300], 60)
            blank = np.zeros_like(photo)
            cv2.imwrite(str(photo_path), np.hstack([photo, blank]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def build_sheet(out: Path, arms: list[str]) -> None:
    photos = sorted((out / "photos").glob("*.jpg"))
    if not photos:
        return
    rows = [np.hstack([cv2.imread(str(p)) for p in photos])]
    for arm in arms:
        tiles = sorted((out / arm / "tiles").glob("*.jpg"))
        if not tiles:
            continue
        images = [
            caption(cv2.imread(str(t)), arm) if i == 0 else cv2.imread(str(t))
            for i, t in enumerate(tiles)
        ]
        row = np.hstack(images)
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    cv2.imwrite(str(out / "contact_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


# ---------------------------------------------------------------- commands


def same_frames(base: dict, other: dict, name: str) -> None:
    if base["frames"] != other["frames"]:
        sys.exit(f"{name}: different held-out frames from {base['arm']}; not comparable")
    for stem, pose in base["val_cameras"].items():
        if max(abs(a - b) for a, b in zip(pose, other["val_cameras"][stem], strict=True)) > 1e-4:
            sys.exit(f"{name}: held-out camera {stem} differs from {base['arm']}; not comparable")


def command_score(args) -> None:
    args.arms = list(dict.fromkeys(args.arms))
    run = args.run.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    SETTINGS["long_side"] = args.long_side
    ctx = Context(run, out, args.refs, args.frame, args.device)
    print(f"frame: {ctx.frame_source} (camera height {ctx.frame.camera_height:.4f})")
    print(f"reference: {ctx.reference['path'] if ctx.reference else 'none (mirror columns n/a)'}")
    previous = load_arms(out)
    base = None
    for arm in args.arms:
        result, tiles = score_arm(ctx, arm, args.device)
        if base is None:
            base = next(iter(previous.values()), None) if previous else None
            base = base or result
        same_frames(base, result, arm)
        folder = out / arm
        folder.mkdir(exist_ok=True)
        (folder / "scoreboard.json").write_text(json.dumps(clean(result), indent=1) + "\n")
        save_tiles(out, arm, tiles, ctx)
        print(f"scored {arm}: " + json.dumps(clean(result["summary"])))
    order = list(dict.fromkeys([*previous, *args.arms]))
    arms = load_arms(out, order)
    print(write_tables(out, arms))
    build_sheet(out, list(arms))


def repeat_noise(arms: dict, pair: list[str]) -> dict[str, float]:
    """Per metric, the absolute difference of the per-frame means of two repeats of the same
    training (same frames), the run-to-run noise a difference between arms must exceed."""
    first, second = pair
    for name in pair:
        if name not in arms:
            sys.exit(f"{name}: no scoreboard.json (declared as a repeat)")
    same_frames(arms[first], arms[second], second)
    noise = {}
    for key in METRICS:
        a = arms[first]["per_frame"].get(key, {})
        b = arms[second]["per_frame"].get(key, {})
        pairs = [(a[s], b[s]) for s in a if a.get(s) is not None and b.get(s) is not None]
        if len(pairs) >= 2:
            noise[key] = abs(float(np.mean([y - x for x, y in pairs])))
    return noise


def command_compare(args) -> None:
    out = args.out.resolve()
    arms = load_arms(out)
    for name in [args.base, *args.arms]:
        if name not in arms:
            sys.exit(f"{name}: no scoreboard.json in {out}")
    base = arms[args.base]
    noise = repeat_noise(arms, args.repeat) if args.repeat else {}
    title = f"# Paired comparison against {args.base}"
    if args.repeat:
        title += f" (repeat-run noise from {args.repeat[0]} vs {args.repeat[1]}, one pair)"
    lines = [title, ""]
    lines.append(
        "| arm | metric | base | arm | change [95% interval] | repeat noise | n | verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in args.arms:
        other = arms[name]
        same_frames(base, other, name)
        notes = []
        if other["settings"] != base["settings"]:
            sys.exit(f"{name}: scored with different settings from {args.base}; not comparable")
        frame_same = other["frame"]["camera_height"] == base["frame"][
            "camera_height"
        ] and np.allclose(other["frame"]["up"], base["frame"]["up"], atol=1e-6)
        if not frame_same:
            notes.append("scene frame differs: frame-dependent metrics n/a")
        reference_same = (other["reference"] or {}).get("digest") == (base["reference"] or {}).get(
            "digest"
        )
        if not reference_same:
            notes.append("mirror reference differs: mirror metrics n/a")
        for key, (label, direction, floor, uses_frame, uses_reference) in METRICS.items():
            if (uses_frame and not frame_same) or (uses_reference and not reference_same):
                lines.append(f"| {name} | {label} | | | | | | n/a |")
                continue
            stems = base["frames"]
            a = [base["per_frame"].get(key, {}).get(s) for s in stems]
            b = [other["per_frame"].get(key, {}).get(s) for s in stems]
            a = [np.nan if v is None else v for v in a]
            b = [np.nan if v is None else v for v in b]
            test = paired_bootstrap(a, b, direction, floor, seed=sorted(METRICS).index(key))
            if test["mean"] is None:
                continue
            verdict, level = test["verdict"], noise.get(key)
            if level is not None and abs(test["mean"]) <= level and verdict != "within noise":
                verdict = "within noise (repeat runs differ as much)"
            lines.append(
                f"| {name} | {label} | {np.nanmean(a):.4g} | {np.nanmean(b):.4g} | "
                f"{test['mean']:+.4g} [{test['low']:+.4g}, {test['high']:+.4g}] | "
                f"{'' if level is None else f'{level:.3g}'} | {test['n']} | {verdict} |"
            )
        lines += [
            f"| {name} | note | {'; '.join(notes) or 'frame and reference match'} | | | | | |"
        ]
    text = "\n".join(lines) + "\n"
    (out / f"compare_{args.base}.md").write_text(text)
    print(text)


def command_reference(args) -> None:
    keep = None if args.keep is None else [int(x) for x in args.keep.split(",")]
    kinds = dict((int(i), k) for i, k in (item.split("=") for item in args.kind))
    checked = {int(x) for x in args.checked.split(",") if x}
    reference = make_reference(args.run.resolve(), args.arm, args.out, keep, kinds, checked)
    print(f"wrote {args.out}: {reference['kinds']} {reference['labels']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    scorer = commands.add_parser("score")
    scorer.add_argument("run", type=Path)
    scorer.add_argument("arms", nargs="+")
    scorer.add_argument("--out", type=Path, required=True)
    scorer.add_argument("--refs", type=Path, default=REFS)
    scorer.add_argument("--frame", type=Path, default=None, help="scene_frame.json to use")
    scorer.add_argument("--long-side", type=int, default=SETTINGS["long_side"])
    scorer.add_argument("--device", default="cuda:0")

    comparer = commands.add_parser("compare")
    comparer.add_argument("out", type=Path, help="the --out folder of `score`")
    comparer.add_argument("base")
    comparer.add_argument("arms", nargs="+")
    comparer.add_argument(
        "--repeat", nargs=2, metavar=("ARM_A", "ARM_B"), help="two repeats of one training"
    )

    maker = commands.add_parser("make-reference")
    maker.add_argument("run", type=Path)
    maker.add_argument("arm")
    maker.add_argument("--out", type=Path, required=True)
    maker.add_argument("--keep", help="plane indices to keep, e.g. 2,3 (default all)")
    maker.add_argument("--kind", action="append", default=[], help="INDEX=KIND, e.g. 0=window")
    maker.add_argument("--checked", default="", help="indices a person has checked, e.g. 0,2,3")

    args = parser.parse_args()
    if args.command == "score":
        command_score(args)
    elif args.command == "compare":
        command_compare(args)
    else:
        command_reference(args)


if __name__ == "__main__":
    main()
