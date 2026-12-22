"""Production viewer asset writers, with no dependency on another checkout."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

from src.bundle.geometry import ALIGNED_TO_VIEWER, transform


def write_glb(path, vertices, faces, colors=None):
    """Indexed floor-frame mesh, usable by the production mesh and collision readers."""
    arrays = [np.asarray(vertices, "<f4"), np.asarray(faces, "<u4").reshape(-1)]
    if colors is not None:
        arrays.append(
            np.column_stack([np.asarray(colors, np.uint8), np.full(len(vertices), 255, np.uint8)])
        )
    chunks, views, offset = [], [], 0
    for array in arrays:
        data = np.ascontiguousarray(array).tobytes()
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        data += b"\0" * (-len(data) % 4)
        chunks.append(data)
        offset += len(data)
    accessors = [
        dict(
            bufferView=0,
            componentType=5126,
            count=len(vertices),
            type="VEC3",
            min=np.min(vertices, 0).tolist(),
            max=np.max(vertices, 0).tolist(),
        ),
        dict(bufferView=1, componentType=5125, count=faces.size, type="SCALAR"),
    ]
    attrs = {"POSITION": 0}
    if colors is not None:
        accessors.append(
            dict(
                bufferView=2, componentType=5121, count=len(vertices), type="VEC4", normalized=True
            )
        )
        attrs["COLOR_0"] = 2
    doc = {
        "asset": {"version": "2.0", "generator": "make-twin RGB-D"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": 1, "mode": 4}]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = b"".join(chunks)
    with Path(path).open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(binary)))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def write_sog(ply, output, config):
    root = Path(__file__).resolve().parents[2]
    modules = Path(config.get("node_modules_dir", root / "node_modules")).resolve()
    cli = modules / "@playcanvas" / "splat-transform" / "bin" / "cli.mjs"
    package = cli.parent.parent / "package.json"
    if not cli.is_file() or not package.is_file():
        raise RuntimeError("Run npm ci in the submission root: local splat-transform is required")
    if json.loads(package.read_text())["version"] != "1.6.0":
        raise RuntimeError("SOG converter must be @playcanvas/splat-transform@1.6.0")
    if not shutil.which("node"):
        raise RuntimeError("Node.js is required to convert the trained splat into scene.sog")
    temporary = output.with_name("scene.converting.sog")
    temporary.unlink(missing_ok=True)
    subprocess.run(
        [
            "node",
            str(cli),
            "-q",
            "-w",
            "-g",
            str(config.get("sog_device", "cpu")),
            "-N",
            str(ply),
            "-H",
            str(config.get("sog_max_sh", 3)),
            str(temporary),
        ],
        check=True,
        cwd=root,
    )
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError("SOG converter did not write a nonempty scene.sog")
    temporary.replace(output)


def timestamps(scene, paths):
    manifest = scene / "ingest" / "frames.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Capture timestamps required: {manifest}")
    data = json.loads(manifest.read_text())["frames"]
    stamps = {r["name"]: float(r["timestamp_s"]) for r in data}
    times = [stamps[p.name] for p in paths]
    if not np.isfinite(times).all() or any(b <= a for a, b in pairwise(times)):
        raise ValueError("Capture timestamps must be finite and strictly increasing")
    return times


def viewer_poses(solution, frame, times):
    out = []
    rotation = ALIGNED_TO_VIEWER @ np.asarray(frame["rotation"])
    for camera, path, t in zip(solution.cameras, solution.image_paths, times, strict=True):
        c2w = np.linalg.inv(camera.world_to_camera)
        out.append(
            {
                "t": float(t),
                "name": Path(path).name,
                "p": transform(c2w[:3, 3], frame["viewer_from_world"]).tolist(),
                "q": Rotation.from_matrix(rotation @ c2w[:3, :3] @ np.diag([1.0, -1.0, -1.0]))
                .as_quat()
                .tolist(),
                "fov": math.degrees(2 * math.atan(camera.height / (2 * camera.intrinsics[1, 1]))),
                "aspect": camera.width / camera.height,
                "split": getattr(camera, "split", "train"),
            }
        )
    return out


def write_video(paths, times, target, source=None):
    """Encode source video when present; otherwise preserve image-sequence timestamps."""
    import av

    with Image.open(paths[0]) as image:
        scale = min(1.0, 1280 / max(image.size))
        width, height = [max(2, int(x * scale) // 2 * 2) for x in image.size]
    output = av.open(str(target), "w")
    stream = output.add_stream("libx264", rate=30)
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    stream.options = {"crf": "23", "preset": "medium", "g": "30"}
    stream.time_base = Fraction(1, 90000)
    end = 0.0
    count = 0
    try:

        def encode(image, t):
            nonlocal end, count
            frame = av.VideoFrame.from_image(image.resize((width, height)))
            frame.pts, frame.time_base = round(t * 90000), Fraction(1, 90000)
            for packet in stream.encode(frame):
                output.mux(packet)
            end, count = float(t), count + 1

        if source is not None and Path(source).is_file():
            with av.open(str(source)) as capture:
                video_stream = capture.streams.video[0]
                start = float(video_stream.start_time or 0) * float(video_stream.time_base)
                last = -1.0
                for frame in tqdm(
                    capture.decode(video=0), desc="Encoding capture video", unit="frame"
                ):
                    if frame.time is None:
                        raise ValueError("Source video has a frame with no timestamp")
                    t = float(frame.time) - start
                    if t < last + 1 / 30 - 0.001:
                        continue
                    # Same display rotation used by ingest, so video and camera images agree.
                    image = frame.to_image()
                    rotation = round(frame.rotation)
                    if rotation % 90:
                        raise ValueError("Only right-angle capture display rotations are supported")
                    if rotation:
                        image = image.rotate(rotation, expand=True)
                    encode(image, t)
                    last = t
        else:
            # Repeated frames provide an honest sparse capture track with its original timeline.
            tail = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
            duration = times[-1] + tail
            index = 0
            for tick in tqdm(
                range(math.ceil(duration * 30)), desc="Encoding sparse capture video", unit="frame"
            ):
                t = tick / 30
                while index + 1 < len(times) and times[index + 1] <= t:
                    index += 1
                with Image.open(paths[index]) as image:
                    encode(image.convert("RGB"), t)
        for packet in stream.encode():
            output.mux(packet)
    finally:
        output.close()
    if not count:
        raise ValueError("No video frames encoded")
    return dict(
        url=target.name,
        bytes=target.stat().st_size,
        width=width,
        height=height,
        fps=30.0,
        duration_s=end + 1 / 30,
    )


def building_outline(walk, cell, gap_m=0.6, margin_m=1.2):
    """Where free fly may go (walkable.png): inside the building, not only the walkable cells.

    The viewer drops the camera the moment it leaves this map, so it must cover what lies
    between walkable floor too: obstacle margins, furniture and seat blocks enclosed by aisles.
    Walkable cells, gaps up to 2 * gap_m closed, enclosed holes filled, plus a margin_m rim:
    the viewer's own off-map distance from walkable floor (OUT_M = 1.2 m, web-viewer
    src/fall.ts), so this map never drops the camera sooner than that rule. Walls still stop
    the camera through the mesh collider.
    """
    from scipy import ndimage

    def disk(radius_m):
        r = max(1, round(radius_m / cell))
        y, x = np.ogrid[-r : r + 1, -r : r + 1]
        return x * x + y * y <= r * r

    pad = max(1, round(gap_m / cell)) + 1
    padded = np.pad(walk, pad)
    closed = ndimage.binary_closing(padded, structure=disk(gap_m))[pad:-pad, pad:-pad]
    inside = ndimage.binary_fill_holes(closed)
    return inside | ndimage.binary_dilation(walk, structure=disk(margin_m))


def write_maps(vertices, colors, frame, grid, out):
    """Minimap is independent RGB-D geometry, not splat-derived navigation."""
    xyz = transform(vertices, frame["floor_from_world"])
    ny, nx = grid["walk"].shape
    ij = ((xyz[:, :2] - grid["origin"]) / grid["cell"]).astype(int)
    keep = (
        (xyz[:, 2] >= -0.15)
        & (xyz[:, 2] <= 1.9)
        & (ij[:, 0] >= 0)
        & (ij[:, 0] < nx)
        & (ij[:, 1] >= 0)
        & (ij[:, 1] < ny)
    )
    flat = ij[keep, 1] * nx + ij[keep, 0]
    counts = np.bincount(flat, minlength=nx * ny)
    sums = np.stack(
        [np.bincount(flat, weights=colors[keep, c], minlength=nx * ny) for c in range(3)], axis=1
    )
    rgba = np.column_stack([sums / np.maximum(counts, 1)[:, None], (counts > 0) * 255])
    # Floor +y is viewer -z, so flip the image vertically for both maps.
    Image.fromarray(np.uint8(rgba.reshape(ny, nx, 4)[::-1])).save(out / "minimap.png")
    outline = building_outline(grid["walk"], grid["cell"])
    Image.fromarray(np.uint8(outline[::-1]) * 255).save(out / "walkable.png")
    lo = np.asarray(grid["origin"])
    hi = lo + np.array([nx, ny]) * grid["cell"]
    bounds = {
        "width": int(nx),
        "height": int(ny),
        "x": [lo[0] / 1.5, hi[0] / 1.5],
        "z": [-hi[1] / 1.5, -lo[1] / 1.5],
    }
    minimap = dict(url="minimap.png", **bounds)
    # Camera height limits (viewer units, 1 = 1.5 m): 0.375 m above the lowest walkable floor to
    # 2.4 m above the highest; one floor at z = 0 gives the old [0.25, 1.6].
    floor = grid.get("floor")
    low, high = 0.0, 0.0
    if floor is not None and np.isfinite(floor).any():
        low, high = float(np.nanmin(floor)), float(np.nanmax(floor))
    y = [(low + 0.375) / 1.5, (high + 2.4) / 1.5]
    walkable = dict(url="walkable.png", **bounds, y=y, share=float(np.mean(outline)))
    return minimap, walkable
