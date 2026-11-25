"""Splat → mesh → walkable surface: TSDF fusion of the splat's rendered depth, marching
cubes, geometric checks, decimation and a mesh-derived nav grid (all in the floor frame
of `spacegen.navmap`: metres, z up, floor z = 0)."""

from .checks import ceiling_check, depth_agreement, floor_check, floor_layers, wall_layers
from .navsurface import compare_grids, mesh_evidence, mesh_navgrid, overlay_picture
from .raster import rasterize_depth
from .simplify import cluster_vertices, decimate_to
from .volume import (
    FloorTransform,
    View,
    VolumeBox,
    extract_surface,
    fuse_tsdf,
    keep_components,
    render_views,
    vertex_colours,
    volume_box,
)

__all__ = [
    "FloorTransform",
    "View",
    "VolumeBox",
    "ceiling_check",
    "cluster_vertices",
    "compare_grids",
    "decimate_to",
    "depth_agreement",
    "extract_surface",
    "floor_check",
    "floor_layers",
    "fuse_tsdf",
    "keep_components",
    "mesh_evidence",
    "mesh_navgrid",
    "overlay_picture",
    "rasterize_depth",
    "render_views",
    "vertex_colours",
    "volume_box",
    "wall_layers",
]
