"""HTTP server for the Android AR app: scenes, localisation, ARCore alignment and routes.

  uv run --extra arnav python -m spacegen.arnav.server <scenes.json> [--host 0.0.0.0] [--port 8765]
      [--web <Gausswalk app build> --assets <Gausswalk build/assets>]

``scenes.json`` maps a scene id to its inputs (paths may be relative to the file)::

    {"house": {"title": "House", "run": ".../outputs/spacegen/new_home_r2",
               "nav": ".../nav", "bundle": ".../nav_bundle.json"}}

Endpoints (JSON; all positions in the floor frame, metres, z up, see ``spacegen.arnav``):
    GET  /health
    GET  /scenes                          ids and titles
    GET  /scene/{id}/bundle               the scene's nav_bundle.json (POIs, rooms, grid)
    POST /localize                        multipart: ``meta`` (JSON) + ``image`` (JPEG)
    POST /route                           {"scene", "from_xy", "poi" | "to_xy"}

With ``--web`` and ``--assets`` it also serves the twin view the app opens: the Gausswalk page
(``vite build`` output) at ``/`` and the scene assets (splat LOD blocks, POIs, mesh) at
``/assets``, so the phone needs only this one address. Scene ids must match the asset folders.

``meta`` of /localize: ``scene``, ``session`` (any id; one ARCore alignment per session),
``intrinsics`` [fx, fy, cx, cy] in the JPEG's pixels, ``arcore_from_camera`` (16 floats,
column-major as ARCore's ``Pose.toMatrix``), optional ``reset``, optional ``rotate_cw``
(0/90/180/270: turn the JPEG clockwise to upright first; intrinsics and pose follow).
"""

import argparse
import io
import json
import threading
import time
from pathlib import Path

import numpy as np


def rotate_upright(rgb: np.ndarray, intrinsics: list, arcore_from_glcam, rotate_cw: int):
    """Turn an image clockwise by ``rotate_cw`` degrees; intrinsics and the GL camera pose follow.

    One clockwise quarter turn of a W×H image: new pixel (u', v') = (H - v, u), so
    fx' = fy, fy' = fx, cx' = H - cy, cy' = cx, and the new camera's x axis is the old -y.
    """
    turns = (rotate_cw // 90) % 4
    # GL camera axes (x right, y up): new x = old -y (in COLMAP terms) = old +y in GL terms.
    quarter = np.array([[0.0, -1.0, 0, 0], [1.0, 0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    for _ in range(turns):
        height = rgb.shape[0]
        rgb = np.ascontiguousarray(np.rot90(rgb, k=-1))
        fx, fy, cx, cy = intrinsics
        intrinsics = [fy, fx, height - cy, cx]
        if arcore_from_glcam is not None:
            arcore_from_glcam = arcore_from_glcam @ quarter
    return rgb, intrinsics, arcore_from_glcam


def create_app(
    scenes_path: Path, device: str = "cuda", web: Path | None = None, assets: Path | None = None
):
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.responses import FileResponse
    from PIL import Image
    from pydantic import BaseModel

    from ..navmap import route
    from .align import ArcoreAlignment
    from .localize import Localizer
    from .locmap import LocMap

    base = scenes_path.parent
    scenes = {
        key: {
            name: (str((base / value).resolve()) if name in ("run", "nav", "bundle") else value)
            for name, value in entry.items()
        }
        for key, entry in json.loads(scenes_path.read_text()).items()
    }
    localizers: dict[str, Localizer] = {}
    alignments: dict[str, ArcoreAlignment] = {}
    lock = threading.Lock()  # one GPU, one request at a time
    app = FastAPI(title="Namma Space AR")

    def scene(scene_id: str) -> dict:
        if scene_id not in scenes:
            raise HTTPException(404, f"unknown scene {scene_id}")
        return scenes[scene_id]

    def localizer(scene_id: str) -> Localizer:
        if scene_id not in localizers:
            entry = scene(scene_id)
            localizers[scene_id] = Localizer(
                LocMap.load(Path(entry["run"]), Path(entry["nav"])), device
            )
        return localizers[scene_id]

    @app.get("/health")
    def health():
        return {"ok": True, "scenes": list(scenes), "loaded": list(localizers)}

    @app.get("/scenes")
    def list_scenes():
        return [{"id": key, "title": entry.get("title", key)} for key, entry in scenes.items()]

    @app.get("/scene/{scene_id}/bundle")
    def bundle(scene_id: str):
        return FileResponse(scene(scene_id)["bundle"], media_type="application/json")

    @app.post("/localize")
    def localize(meta: str = Form(...), image: UploadFile = File(...)):  # noqa: B008 (FastAPI idiom)
        info = json.loads(meta)
        start = time.perf_counter()
        rgb = np.asarray(Image.open(io.BytesIO(image.file.read())).convert("RGB"))
        intrinsics = list(info["intrinsics"])
        arcore_from_camera = None
        if "arcore_from_camera" in info:
            arcore_from_camera = (
                np.array(info["arcore_from_camera"], float).reshape(4, 4).T
            )  # column-major
        rgb, intrinsics, arcore_from_camera = rotate_upright(
            rgb, intrinsics, arcore_from_camera, int(info.get("rotate_cw", 0))
        )
        with lock:
            result = localizer(info["scene"]).localize(rgb, intrinsics)
        key = f"{info['scene']}/{info.get('session', 'default')}"
        if info.get("reset") or key not in alignments:
            alignments[key] = ArcoreAlignment()
        alignment = alignments[key]
        answer = result.to_dict()
        if result.ok and arcore_from_camera is not None:
            answer["alignment"] = alignment.add(
                arcore_from_camera, result.floor_from_camera, weight=result.inliers
            )
        if alignment.ready:
            # Row-major 4×4; the app transposes for OpenGL.
            answer["floor_from_arcore"] = np.round(alignment.floor_from_arcore(), 6).tolist()
            answer["arcore_from_floor"] = np.round(alignment.arcore_from_floor(), 6).tolist()
        answer["server_seconds"] = time.perf_counter() - start
        return answer

    class RouteRequest(BaseModel):
        scene: str
        from_xy: list[float]
        poi: str | None = None
        to_xy: list[float] | None = None

    @app.post("/route")
    def plan(request: RouteRequest):
        entry = scene(request.scene)
        grid = localizer(request.scene).map.grid
        goal, target = request.to_xy, None
        if request.poi:
            data = json.loads(Path(entry["bundle"]).read_text())
            places = {p["id"]: p for p in data["pois"]} | {r["id"]: r for r in data["rooms"]}
            if request.poi not in places:
                raise HTTPException(404, f"unknown place {request.poi}")
            target = places[request.poi]
            goal = target["standing_point"]["xy_m"]
        if goal is None:
            raise HTTPException(400, "give poi or to_xy")
        answer = route(grid, request.from_xy, goal).to_dict()
        answer.pop("polyline_world", None)
        answer["goal_xy"] = goal
        if target:
            answer["target"] = {
                "id": request.poi,
                "label": target.get("label"),
                "centre_m": target.get("centre_m"),
            }
        return answer

    # The twin view and its assets, after the API routes so those keep precedence.
    if assets is not None:
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=assets), name="assets")
    if web is not None:
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--web", type=Path, help="Gausswalk app build (vite build --outDir)")
    parser.add_argument("--assets", type=Path, help="Gausswalk build/assets (scene folders)")
    args = parser.parse_args()

    import uvicorn

    app = create_app(args.scenes, args.device, args.web, args.assets)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
