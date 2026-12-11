"""AR navigation: put a phone camera into a run's floor frame and serve routes to the AR app.

Frames used here (all right-handed):

- SfM world: the run's COLMAP model (``sfm/sparse/0``), arbitrary units.
- Floor frame: ``floor = (world - origin) @ rotation.T * metres_per_unit`` from the run's nav
  grid (``nav/grid.json``); x, y on the floor in metres, z up, floor at z = 0. Routes, rooms
  and POIs of ``nav_bundle.json`` are in this frame.
- COLMAP camera: x right, y down, z forward (the viewing direction).
- ARCore world: metres, +Y up (gravity), origin where the session started. ARCore camera poses
  follow OpenGL: x right, y up, -z forward, "right" and "up" relative to the CPU image readout.
"""

from .align import ArcoreAlignment, arcore_to_zup, gl_to_colmap_camera
from .localize import Localizer, LocalizeResult
from .locmap import LocMap

__all__ = [
    "ArcoreAlignment",
    "LocMap",
    "LocalizeResult",
    "Localizer",
    "arcore_to_zup",
    "gl_to_colmap_camera",
]
