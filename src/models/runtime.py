"""Setup-time runtime checks and real gsplat CUDA forward/backward preflight."""

import os
import shutil
import sys
from pathlib import Path


def check_runtime():
    from .cuda import configure_cuda

    configure_cuda()
    import bitsandbytes
    import diffusers
    import gsplat
    import lightning
    import open3d
    import timm
    import torch
    import transformers
    import triton
    from transformers import Qwen3_5ForConditionalGeneration

    from src.training.raster import ensure_cuda_extension

    from .silica import SILICA

    for module in (
        torch,
        transformers,
        diffusers,
        bitsandbytes,
        gsplat,
        open3d,
        lightning,
        timm,
        triton,
    ):
        print(f"{module.__name__}: {module.__version__}")
    assert SILICA and Qwen3_5ForConditionalGeneration
    q = torch.randn(1, 2, 4, 8)
    assert torch.nn.functional.scaled_dot_product_attention(q, q, q).shape == q.shape
    if torch.cuda.is_available():
        q = q.cuda()
        assert torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q, q, q)).all()
        print(f"CUDA SDPA: OK ({torch.cuda.get_device_name()})")
        try:
            ensure_cuda_extension()
        except RuntimeError as exc:
            if "precompile it during setup" not in str(exc):
                raise
            # Cold compilation belongs to explicit setup, never first training.
            os.environ.setdefault("MAX_JOBS", "2")
            from gsplat.cuda import _backend

            if _backend._C is None:
                raise RuntimeError("gsplat setup requires a working CUDA toolkit") from exc
        from src.training.model import GaussianModel, render

        model = GaussianModel(
            {
                "means": torch.tensor([[0.1, 0.0, 2.0]], device="cuda"),
                "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"),
                "scales": torch.full((1, 3), -2.0, device="cuda"),
                "opacities": torch.zeros(1, device="cuda"),
                "sh0": torch.ones(1, 1, 3, device="cuda"),
                "shn": torch.empty(1, 0, 3, device="cuda"),
            },
            0,
        )
        rgb, depth, alpha, _ = render(
            model,
            torch.eye(4, device="cuda"),
            torch.tensor([[20.0, 0.0, 15.5], [0.0, 20.0, 15.5], [0.0, 0.0, 1.0]], device="cuda"),
            32,
            32,
        )
        assert torch.isfinite(rgb).all() and (alpha > 0).any()
        (rgb.mean() + depth.mean()).backward()
        torch.cuda.synchronize()
        assert model.params["means"].grad.abs().sum() > 0
        print("gsplat CUDA render + backward: OK")
    else:
        print("CUDA unavailable: CPU SDPA passed; GPU model inference requires CUDA")
    if not shutil.which("ninja") and not (Path(sys.executable).parent / "ninja").is_file():
        raise RuntimeError("ninja is required to compile gsplat CUDA extensions")
    if not shutil.which("nvcc"):
        print("nvcc not on PATH: gsplat JIT needs a CUDA toolkit (set CUDA_HOME/PATH)")


if __name__ == "__main__":
    check_runtime()
