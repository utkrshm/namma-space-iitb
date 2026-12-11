"""Camera pose of one photo in a run's floor frame (retrieval → LightGlue → PnP).

The same models as the run's SfM: DINOv2 global descriptors for retrieval, ALIKED keypoints
matched with LightGlue against the retrieved map frames, then COLMAP's LO-RANSAC PnP on the
2D–3D matches. Query intrinsics are a pinhole camera in the query's own pixels.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np

from .locmap import LocMap


@dataclass
class LocalizeResult:
    ok: bool
    reason: str = ""
    floor_from_camera: np.ndarray | None = None  # 4×4, COLMAP camera axes, metres
    inliers: int = 0
    matches: int = 0
    retrieved: list[str] | None = None
    seconds: dict | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "floor_from_camera": None
            if self.floor_from_camera is None
            else np.round(self.floor_from_camera, 5).tolist(),
            "inliers": self.inliers,
            "matches": self.matches,
            "retrieved": self.retrieved,
            "seconds": self.seconds,
        }


class Localizer:
    """Loads the models once; ``localize`` is then about 0.1–0.3 s per photo on the GPU."""

    def __init__(self, locmap: LocMap, device: str = "cuda", top_k: int = 6, min_inliers: int = 40):
        import torch
        from lightglue import ALIKED, LightGlue
        from transformers import AutoImageProcessor, AutoModel

        config = json.loads((locmap.run / "sfm" / "report.json").read_text())["config"]
        self.map, self.device, self.top_k, self.min_inliers = locmap, device, top_k, min_inliers
        self.feature_long_side = config["feature_long_side"]
        self.extractor = (
            ALIKED(
                max_num_keypoints=config["max_keypoints"],
                detection_threshold=config["detection_threshold"],
            )
            .eval()
            .to(device)
        )
        self.matcher = LightGlue(features="aliked").eval().to(device)
        self.processor = AutoImageProcessor.from_pretrained(config["descriptor_model"])
        self.descriptor_model = (
            AutoModel.from_pretrained(config["descriptor_model"]).eval().to(device)
        )
        self.torch = torch

    def _global(self, rgb: np.ndarray) -> np.ndarray:
        inputs = self.processor(images=[rgb], return_tensors="pt").to(self.device)
        output = self.descriptor_model(**inputs).last_hidden_state[:, 0]
        return self.torch.nn.functional.normalize(output, dim=-1)[0].cpu().numpy()

    def _local(self, rgb: np.ndarray) -> dict:
        torch = self.torch
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        resize = min(self.feature_long_side, max(rgb.shape[:2]))
        feature = self.extractor.extract(tensor, resize=resize)
        return {
            "keypoints": feature["keypoints"],
            "descriptors": feature["descriptors"],
            "image_size": torch.tensor(
                [rgb.shape[1], rgb.shape[0]], dtype=torch.float32, device=self.device
            )[None],
        }

    def localize(
        self, rgb: np.ndarray, intrinsics, exclude: set[str] = frozenset()
    ) -> LocalizeResult:
        """``rgb``: H×W×3 uint8. ``intrinsics``: (fx, fy, cx, cy) in its pixels.

        ``exclude`` drops map frames from retrieval (used by the held-out accuracy test).
        """
        import pycolmap

        torch, start = self.torch, time.perf_counter()
        seconds = {}
        with torch.inference_mode():
            query_global = self._global(rgb)
            similarity = self.map.descriptors @ query_global
            order = [
                i
                for i in np.argsort(-similarity)
                if self.map.names[i] in self.map.image_of and self.map.names[i] not in exclude
            ][: self.top_k]
            retrieved = [self.map.names[i] for i in order]
            seconds["retrieval"] = time.perf_counter() - start

            query = self._local(rgb)
            points2d, ids = [], []
            for name in retrieved:
                ref = self.map.features(name)
                ref_t = {
                    "keypoints": torch.from_numpy(ref["keypoints"])[None].to(self.device),
                    "descriptors": torch.from_numpy(ref["descriptors"].astype(np.float32))[None].to(
                        self.device
                    ),
                    "image_size": torch.from_numpy(ref["image_size"])[None].to(self.device),
                }
                pairs = self.matcher({"image0": query, "image1": ref_t})["matches"][0].cpu().numpy()
                point_ids = self.map.point_ids(name)[pairs[:, 1]]
                keep = point_ids >= 0
                points2d.append(query["keypoints"][0].cpu().numpy()[pairs[keep, 0]])
                ids.append(point_ids[keep])
            seconds["matching"] = time.perf_counter() - start - seconds["retrieval"]

        points2d = np.concatenate(points2d) if points2d else np.zeros((0, 2))
        ids = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        # One 2D keypoint can match the same 3D point through several map frames: keep one.
        _, first = np.unique(
            np.column_stack((np.round(points2d, 1), ids)), axis=0, return_index=True
        )
        points2d, ids = points2d[first], ids[first]
        if len(ids) < self.min_inliers:
            return LocalizeResult(
                False,
                f"only {len(ids)} 2D-3D matches",
                matches=len(ids),
                retrieved=retrieved,
                seconds=seconds,
            )

        fx, fy, cx, cy = intrinsics
        camera = pycolmap.Camera(
            model="PINHOLE", width=rgb.shape[1], height=rgb.shape[0], params=[fx, fy, cx, cy]
        )
        options = pycolmap.AbsolutePoseEstimationOptions()
        options.ransac.max_error = 8.0  # pixels; the query is phone-sized and unrefined
        # Keypoints use integer pixel centres; COLMAP uses pixel corners (+0.5), as in sfm.mapping.
        answer = pycolmap.estimate_and_refine_absolute_pose(
            points2d + 0.5, self.map.point_xyz(ids), camera, options
        )
        seconds["pose"] = time.perf_counter() - start - seconds["retrieval"] - seconds["matching"]
        seconds["total"] = time.perf_counter() - start
        if answer is None:
            return LocalizeResult(
                False, "PnP failed", matches=len(ids), retrieved=retrieved, seconds=seconds
            )
        inliers = int(answer["num_inliers"])
        if inliers < self.min_inliers:
            return LocalizeResult(
                False,
                f"only {inliers} PnP inliers",
                inliers=inliers,
                matches=len(ids),
                retrieved=retrieved,
                seconds=seconds,
            )
        pose = self.map.floor_from_camera(answer["cam_from_world"])
        return LocalizeResult(True, "", pose, inliers, len(ids), retrieved, seconds)
