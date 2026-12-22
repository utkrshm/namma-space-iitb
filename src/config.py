"""Grouped TOML validation and config-relative filesystem paths."""

from __future__ import annotations

import math
import re
import tomllib
from pathlib import Path

from src.camera_config import IngestConfig, SfmConfig


def ingest_settings(values):
    """Resolve old ingest aliases without disabling motion-adaptive selection."""
    settings = dict(values)
    if "long_side" in settings:
        if "max_long_side" in settings:
            raise ValueError("Use only ingest.max_long_side, not both long-side names")
        settings["max_long_side"] = settings.pop("long_side")
    if "fps" in settings:
        fps = settings.pop("fps")
        if not isinstance(fps, (int, float)) or fps <= 0:
            raise ValueError("ingest.fps must be positive")
        settings.setdefault("max_gap_s", 1 / fps)
    return IngestConfig(**settings)


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    sections = (
        "scene",
        "ingest",
        "pockettrack",
        "sfm",
        "depth",
        "models",
        "training",
        "geometry",
        "labeling",
        "bundle",
        "runtime",
    )
    unknown = set(config) - set(sections)
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    for section in sections:
        config.setdefault(section, {})
        if not isinstance(config[section], dict):
            raise ValueError(f"[{section}] must be a table")
    if not config["scene"].get("id"):
        raise ValueError("[scene].id is required")
    scene_id = config["scene"]["id"]
    if not isinstance(scene_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", scene_id):
        raise ValueError("[scene].id must be a single safe directory name")
    ingest_settings(config["ingest"])
    from src.ingest.pockettrack import PocketTrackOptions

    try:
        pockettrack_settings = {
            key: value
            for key, value in config["pockettrack"].items()
            if key not in {"matching_database", "pretriangulated_model"}
        }
        PocketTrackOptions(**pockettrack_settings)
    except TypeError as error:
        raise ValueError(f"Invalid [pockettrack] settings: {error}") from error
    for key in ("matching_database", "pretriangulated_model"):
        if key in config["pockettrack"]:
            value = config["pockettrack"][key]
            if not isinstance(value, str) or not value:
                raise ValueError(f"pockettrack.{key} must be a nonempty path")
            config["pockettrack"][key] = str((path.parent / Path(value).expanduser()).resolve())
    SfmConfig(**config["sfm"])
    training = config["training"]
    training.setdefault("gaussian_count", 1_500_000)
    if (
        isinstance(training["gaussian_count"], bool)
        or not isinstance(training["gaussian_count"], int)
        or training["gaussian_count"] <= 0
    ):
        raise ValueError("training.gaussian_count must be a positive integer")
    allowed = {
        "scene": {"id", "title", "output_dir"},
        "depth": {
            "max_long_side",
            "metres_per_unit",
            "sources",
            "min_angle_deg",
            "max_angle_deg",
            "silica_resolution",
            "silica_threshold",
            "seed",
            "min_support",
            "reflective_fill_radius",
        },
        "models": {
            "da2_weights",
            "mvsa_repo",
            "mvsa_weights",
            "silica_weights",
            "silica_model",
        },
        "training": {
            "mode",
            "gaussian_count",
            "steps",
            "depth_weight",
            "normal_weight",
            "sh_degree",
            "resolution",
            "blocks",
            "joint",
            "means_lr",
            "scales_lr",
            "quats_lr",
            "opacity_lr",
            "sh_lr",
            "max_gaussians",
            "noise_lr",
            "refine_start",
            "refine_stop",
            "refine_every",
            "min_opacity",
            "mcmc_relocation",
            "seed",
        },
        "geometry": {
            "voxel_size",
            "truncation",
            "max_depth",
            "frame_stride",
            "min_confidence",
            "max_triangles",
        },
        "labeling": {
            "model",
            "four_bit",
            "special_instructions",
            "long_side",
            "frame_stride",
            "max_new_tokens",
            "dedup_radius_m",
            "max_mesh_triangles",
            "reuse_answers",
            "backend",
            "vllm_python",
            "min_confidence",
            "min_sightings",
        },
        "bundle": {"nav_cell", "node_modules_dir", "sog_device", "sog_max_sh", "navigation"},
        "runtime": {"device", "resume"},
    }
    for section, keys in allowed.items():
        unknown = set(config[section]) - keys
        if unknown:
            raise ValueError(f"Unknown settings in [{section}]: {sorted(unknown)}")
    labeling = config["labeling"]
    if labeling.get("backend", "transformers") not in ("transformers", "vllm"):
        raise ValueError("labeling.backend must be 'transformers' or 'vllm'")
    if labeling.get("min_confidence", "medium") not in ("low", "medium", "high"):
        raise ValueError("labeling.min_confidence must be 'low', 'medium' or 'high'")
    for subsection, keys in (
        ("blocks", {"enabled", "count", "max_images", "gaussian_count", "steps", "overlap"}),
        ("joint", {"steps", "gaussian_count"}),
    ):
        table = training.get(subsection, {})
        if not isinstance(table, dict) or set(table) - keys:
            raise ValueError(f"Invalid settings in [training.{subsection}]")
    positive = {
        "depth": (
            "max_long_side",
            "metres_per_unit",
            "sources",
            "silica_resolution",
            "min_support",
        ),
        "geometry": ("voxel_size", "truncation", "max_depth", "frame_stride"),
        "training": ("steps", "resolution", "max_gaussians", "refine_every"),
        "labeling": (
            "long_side",
            "frame_stride",
            "max_new_tokens",
            "dedup_radius_m",
            "max_mesh_triangles",
        ),
        "bundle": ("nav_cell",),
    }
    for section, keys in positive.items():
        for key in keys:
            value = config[section].get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{section}.{key} must be positive and finite")
    integer_keys = {
        "depth": (
            "max_long_side",
            "sources",
            "silica_resolution",
            "seed",
            "min_support",
            "reflective_fill_radius",
        ),
        "geometry": ("frame_stride", "max_triangles"),
        "training": (
            "steps",
            "sh_degree",
            "max_gaussians",
            "refine_start",
            "refine_stop",
            "refine_every",
            "seed",
        ),
        "labeling": (
            "long_side",
            "frame_stride",
            "max_new_tokens",
            "max_mesh_triangles",
            "min_sightings",
        ),
        "bundle": ("sog_max_sh",),
    }
    for section, keys in integer_keys.items():
        for key in keys:
            value = config[section].get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{section}.{key} must be a nonnegative integer")
    if config["geometry"].get("max_triangles", 1_000_000) < 4:
        raise ValueError("geometry.max_triangles must be >= 4")
    for name, table in (
        ("blocks", training.get("blocks", {})),
        ("joint", training.get("joint", {})),
    ):
        for key, value in table.items():
            if key == "enabled":
                if type(value) is not bool:
                    raise ValueError("training.blocks.enabled must be boolean")
            elif key == "overlap":
                continue  # Validated as a fraction below.
            elif type(value) is not int or value < (0 if key == "count" else 1):
                raise ValueError(
                    f"training.{name}.{key} must be a positive integer (count may be 0)"
                )
    overlap = training.get("blocks", {}).get("overlap", 0.2)
    if not isinstance(overlap, (int, float)) or isinstance(overlap, bool) or not 0 <= overlap <= 1:
        raise ValueError("training.blocks.overlap must be between 0 and 1")
    for section, key in (
        ("runtime", "resume"),
        ("labeling", "four_bit"),
        ("labeling", "reuse_answers"),
        ("training", "mcmc_relocation"),
    ):
        if key in config[section] and type(config[section][key]) is not bool:
            raise ValueError(f"{section}.{key} must be boolean")
    for section, keys in (
        ("scene", ("title", "output_dir")),
        ("labeling", ("model", "special_instructions")),
        ("runtime", ("device",)),
        ("models", allowed["models"]),
        ("bundle", ("node_modules_dir", "sog_device")),
    ):
        for key in keys:
            if key in config[section] and not isinstance(config[section][key], str):
                raise ValueError(f"{section}.{key} must be a string")
    if config["depth"].get("max_long_side", 640) < 32:
        raise ValueError("depth.max_long_side must be >= 32")
    if config["depth"].get("sources", 7) < 2:
        raise ValueError("depth.sources must be >= 2")
    for section, key in (("depth", "silica_threshold"), ("geometry", "min_confidence")):
        if key in config[section] and not 0 <= config[section][key] <= 1:
            raise ValueError(f"{section}.{key} must be between 0 and 1")
    if not 0 <= config["bundle"].get("sog_max_sh", 3) <= 3:
        raise ValueError("bundle.sog_max_sh must be between 0 and 3")
    if (
        not 0
        <= config["depth"].get("min_angle_deg", 1)
        < config["depth"].get("max_angle_deg", 45)
        <= 180
    ):
        raise ValueError("depth angles must satisfy 0 <= min_angle_deg < max_angle_deg <= 180")
    if training.get("mode", "single") not in ("single", "blocks"):
        raise ValueError("training.mode must be single or blocks")
    if training.get("normal_weight", 0) != 0:
        raise ValueError(
            "Normal supervision is not part of this pipeline; training.normal_weight must be 0"
        )
    if not 0 <= training.get("sh_degree", 3) <= 3:
        raise ValueError("training.sh_degree must be between 0 and 3")
    for name in ("depth_weight", "min_opacity"):
        if name in training and not math.isfinite(training[name]):
            raise ValueError(f"training.{name} must be finite")
    for table, keys in (
        ("models", allowed["models"]),
        ("bundle", {"node_modules_dir"}),
    ):
        for key in keys:
            value = config[table].get(key)
            if value:
                config[table][key] = str((path.parent / Path(value).expanduser()).resolve())
    output = Path(config["scene"].get("output_dir", "outputs")).expanduser()
    config["scene"]["output_dir"] = str((path.parent / output).resolve())
    config["scene"].setdefault("title", scene_id)
    label_model = config["labeling"].get("model")
    if label_model and (
        label_model.startswith(("/", ".", "~")) or (path.parent / label_model).exists()
    ):
        config["labeling"]["model"] = str((path.parent / Path(label_model).expanduser()).resolve())
    descriptor_model = config["sfm"].get("descriptor_model")
    if descriptor_model and (
        descriptor_model.startswith(("/", ".", "~")) or (path.parent / descriptor_model).exists()
    ):
        config["sfm"]["descriptor_model"] = str(
            (path.parent / Path(descriptor_model).expanduser()).resolve()
        )
    from src.bundle.navigation import NavigationSettings

    # Raises on unknown or invalid [bundle.navigation] settings.
    NavigationSettings.from_config(config["bundle"].get("navigation"))
    return config
