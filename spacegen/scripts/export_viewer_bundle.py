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

from spacegen.navmap import load_navgrid
from spacegen.viewer_export import (
    build_bundle,
    read_ply_plan_points,
    viewer_from_world_builder,
    write_bundle,
)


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
    args = parser.parse_args()

    grid = load_navgrid(args.nav)
    contract = json.loads((args.pois / "pois.json").read_text())

    matrix, source, unit, provenance = (
        None,
        "none: pass viewer_from_world to createNavKit",
        None,
        {},
    )
    if args.scene_frame:
        frame = json.loads(args.scene_frame.read_text())
        unit = float(frame["camera_height"]) * grid.mpu
    if args.viewer_meta:
        meta = json.loads(args.viewer_meta.read_text())
        matrix = [float(v) for v in meta["viewer_from_world"]]
        source = "meta.json of the web viewer's scene (exact)"
        provenance["viewer_meta"] = str(args.viewer_meta)
    elif args.scene_frame and args.splat_ply:
        xyz, opacity = read_ply_plan_points(args.splat_ply)
        matrix = viewer_from_world_builder(frame, xyz, opacity).flatten().tolist()
        source = (
            "web-viewer tools/build_scene.py arithmetic from scene_frame.json and the splat PLY"
        )
        provenance |= {"scene_frame": str(args.scene_frame), "splat_ply": str(args.splat_ply)}

    provenance |= {"nav": str(args.nav), "pois": str(args.pois)}
    bundle = build_bundle(args.run, grid, contract, matrix, source, unit, provenance)
    sizes = write_bundle(args.out, bundle, args.pois)
    if args.add_to_meta:
        if not args.viewer_meta:
            parser.error("--add-to-meta needs --viewer-meta")
        meta = json.loads(args.viewer_meta.read_text())
        meta["nav"] = {"url": "nav_bundle.json", "bytes": sizes["bundle_bytes"], "version": 1}
        args.viewer_meta.write_text(json.dumps(meta, indent=1))
    print(json.dumps({"out": str(args.out), "pois": len(bundle["pois"]),
                      "rooms": len(bundle["rooms"]), **sizes}))  # fmt: skip


if __name__ == "__main__":
    main()
