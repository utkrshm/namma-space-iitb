"""Real upstream DA2, Niantic MVSAnywhere and SILICA model adapters.

Only model code/checkpoints live outside this package, at registry-configured paths.
No depth inference subprocess, alternate stereo implementation, or synthetic inputs.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def configure_torch(device):
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("depth inference requested CUDA but CUDA is unavailable")
    torch.set_float32_matmul_precision("high")
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)


def read_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"cannot read RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cached_mvsa_download(checkpoint):
    """Allow only the provisioned checkpoint, including registry-managed symlinks."""
    checkpoint = Path(checkpoint).resolve()

    def download(url, dst, *args, **kwargs):
        if str(url).endswith("/mvsanywhere_hero.ckpt"):
            if Path(dst).resolve() != checkpoint:
                raise RuntimeError("unexpected upstream MVSAnywhere checkpoint destination")
            return None
        raise RuntimeError(f"unprovisioned model dependency attempted a download: {url}")

    return download


class Monocular:
    def __init__(self, weights, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(str(weights), local_files_only=True)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(str(weights), local_files_only=True)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def __call__(self, rgb, shape):
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        raw = self.model(**inputs).predicted_depth[:, None]
        return (
            torch.nn.functional.interpolate(raw, size=shape, mode="bilinear", align_corners=False)[
                0, 0
            ]
            .float()
            .cpu()
            .numpy()
        )


class MultiView:
    def __init__(self, repo, weights, device):
        repo, weights = Path(repo).resolve(), Path(weights).resolve()
        checkpoint = weights / "mvsanywhere_hero.ckpt"
        if not checkpoint.is_file() or not (repo / "hubconf.py").is_file():
            raise FileNotFoundError(
                f"MVSAnywhere requires {checkpoint} and {repo / 'hubconf.py'}; run setup"
            )
        from ..models.mvsanywhere import import_mvsanywhere

        module = import_mvsanywhere(repo)
        import mvsanywhere.options as options

        torch.serialization.add_safe_globals(
            [
                v
                for v in vars(options).values()
                if isinstance(v, type) and v.__module__ == "mvsanywhere.options"
            ]
        )
        download = torch.hub.download_url_to_file

        # Upstream unconditionally downloads into cwd and parses argv. Scope both
        # workarounds strictly to construction, restoring process state on failure.
        here, argv = Path.cwd(), sys.argv
        try:
            os.chdir(weights)
            sys.argv = sys.argv[:1]
            torch.hub.download_url_to_file = cached_mvsa_download(checkpoint)
            self.model = module.mvsanywhere(pretrained=True).to(device).eval()
        finally:
            torch.hub.download_url_to_file = download
            os.chdir(here)
            sys.argv = argv
        self.device = device

    @torch.inference_mode()
    def __call__(self, images, intrinsics, poses, target_shape, metres_per_unit):
        # Normalize each source independently to the reference pixel grid first:
        # upstream otherwise scales all source intrinsics by reference dimensions.
        height, width = images[0].shape[:2]
        resized, ks = [], []
        for image, k in zip(images, intrinsics, strict=True):
            sh, sw = image.shape[:2]
            k = k.copy()
            k[0] *= width / sw
            k[1] *= height / sh
            resized.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
            ks.append(k)
        result = self.model.preprocess_and_run(
            cur_image=resized[0],
            src_image=resized[1:],
            cur_pose=poses[0],
            src_pose=np.stack(poses[1:]),
            cur_intrinsics=ks[0],
            src_intrinsics=np.stack(ks[1:]),
            target_image_size=list(target_shape),
            device=self.device,
        )
        raw = result["depth_masked"].float().cpu().numpy() / metres_per_unit
        raw[~np.isfinite(raw) | (raw <= 0)] = np.nan
        return raw.astype(np.float32)


class Reflective:
    def __init__(self, weights, device, resolution=768, threshold=0.5, seed=42):
        # The setup worker's local port preserves upstream two-task inference
        # while using modern Diffusers loading and SDPA APIs.
        from ..models.silica import SILICA

        self.device, self.resolution, self.threshold = device, resolution, threshold
        torch.manual_seed(seed)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = SILICA.from_pretrained(
            str(weights), torch_dtype=dtype, local_files_only=True
        ).to(device)
        if hasattr(self.model, "unet") and hasattr(self.model.unet, "set_attn_processor"):
            from diffusers.models.attention_processor import AttnProcessor2_0

            self.model.unet.set_attn_processor(AttnProcessor2_0())
        self.model.set_progress_bar_config(disable=True)

    @torch.inference_mode()
    def __call__(self, rgb):
        rgb = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(self.device) / 127.5 - 1
        vec = torch.eye(2, device=self.device)
        emb = torch.cat((torch.sin(vec), torch.cos(vec)), dim=-1)
        with torch.autocast("cuda", enabled=str(self.device).startswith("cuda")):
            predictions = self.model(
                x0=rgb.repeat(2, 1, 1, 1),
                prompt=["predict glass segmentation", "predict depth map"],
                task_emb=emb,
                timesteps=[999],
                output_type="np",
                processing_res=self.resolution,
                match_input_res=True,
            ).images
        seg = np.asarray(predictions[0], np.float32)
        if seg.max() - seg.min() > 0.1:
            seg = (seg - seg.min()) / (seg.max() - seg.min())
        mask = seg.max(axis=-1) > self.threshold
        disparity = np.asarray(predictions[1], np.float32).mean(axis=-1)
        return disparity, mask
