"""Write the viewer bundle (``nav_bundle.json`` + thumbnails) of a finished run.

    uv run python scripts/export_viewer_bundle.py RUN --nav DIR --pois DIR --out DIR
        [--viewer-meta META.json [--add-to-meta]
         | --scene-frame scene_frame.json --splat-ply scene.ply]

RUN is only a name for the bundle (the run folder is not read). ``--nav`` holds ``grid.json`` +
``grid.npz`` (``scripts/navmap.py``), ``--pois`` holds ``pois.json`` and ``thumbs/``
(``scripts/pois.py``). The viewer-space matrix comes from, in order: ``--viewer-meta`` (the
``meta.json`` the web viewer built for this scene: exact), ``--scene-frame`` + ``--splat-ply``
(the viewer's own arithmetic repeated, see ``spacegen.viewer_export``), or nothing (the viewer
then passes its matrix to ``createNavKit``). CPU only; reads inputs, writes only ``--out``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spacegen.viewer_export import export_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="name of the run (stored in the bundle)")
    parser.add_argument("--nav", type=Path, required=True)
    parser.add_argument("--pois", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--viewer-meta", type=Path, default=None)
    parser.add_argument("--scene-frame", type=Path, default=None)
    parser.add_argument("--splat-ply", type=Path, default=None)
    parser.add_argument(
        "--add-to-meta",
        action="store_true",
        help='with --viewer-meta: add {"nav": {"url": "nav_bundle.json"}} to that meta.json',
    )
    parser.add_argument("--depth", type=Path, default=None, help="depth/ with reflectors.json")
    parser.add_argument("--cameras", type=Path, default=None, help="splat cameras.json")
    parser.add_argument("--frames", type=Path, default=None, help="frames.json (timestamps)")
    parser.add_argument("--images", type=Path, default=None, help="frames/images for thumbnails")
    parser.add_argument("--mesh-glb", type=Path, default=None, help="GLB (floor frame, z up)")
    args = parser.parse_args()

    if args.add_to_meta and not args.viewer_meta:
        parser.error("--add-to-meta needs --viewer-meta")

    result = export_bundle(
        args.run,
        args.nav,
        args.pois,
        args.out,
        args.viewer_meta,
        args.scene_frame,
        args.splat_ply,
        args.add_to_meta,
        args.depth,
        args.cameras,
        args.frames,
        args.images,
        args.mesh_glb,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
