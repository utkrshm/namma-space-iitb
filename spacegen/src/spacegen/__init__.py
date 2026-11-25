"""spacegen: any indoor video (or image folder) → a photoreal, gap-filled 3D splat + tour."""

from .audit import audit_model
from .config import PipelineConfig
from .contracts import Camera, look_at
from .depth import align_depth_maps, align_metric_depth, near_inverse_depth
from .depth_fusion import FusedDepth, FusionSettings, fused_prior
from .exposure import CaptureExposure
from .fill import fill_gaps
from .floor import FloorEstimate, estimate_floor
from .ingest import ingest
from .mesh import extract_surface, fuse_tsdf, mesh_navgrid, volume_box
from .mvs import compute_mvs, gap_seeds
from .navmap import (
    NavGrid,
    Route,
    build_navgrid,
    build_run,
    grid_from_layers,
    load_depth,
    route,
)
from .pipeline import STAGES, run
from .planar import planar_priors
from .pois import build_pois
from .pois_search import search as search_pois
from .reflectors import find_reflectors
from .reslice import reslice, run_solution
from .scale import ScaleVote, estimate_scale
from .scene_frame import SceneFrame, estimate_frame, run_frame
from .sfm import Solution, load_solution, solve_cameras
from .splat import GaussianModel, load_ply, render, save_ply, train_splat
from .support import compute_support, support_map
from .tour import render_tour
from .transients import find_transients

__all__ = [
    "STAGES",
    "Camera",
    "CaptureExposure",
    "FloorEstimate",
    "FusedDepth",
    "FusionSettings",
    "GaussianModel",
    "NavGrid",
    "PipelineConfig",
    "Route",
    "ScaleVote",
    "SceneFrame",
    "Solution",
    "align_depth_maps",
    "align_metric_depth",
    "audit_model",
    "build_navgrid",
    "build_pois",
    "build_run",
    "compute_mvs",
    "compute_support",
    "estimate_floor",
    "estimate_frame",
    "estimate_scale",
    "extract_surface",
    "fill_gaps",
    "find_reflectors",
    "find_transients",
    "fuse_tsdf",
    "fused_prior",
    "gap_seeds",
    "grid_from_layers",
    "ingest",
    "load_depth",
    "load_ply",
    "load_solution",
    "look_at",
    "mesh_navgrid",
    "near_inverse_depth",
    "planar_priors",
    "render",
    "render_tour",
    "reslice",
    "route",
    "run",
    "run_frame",
    "run_solution",
    "save_ply",
    "search_pois",
    "solve_cameras",
    "support_map",
    "train_splat",
    "volume_box",
]
