"""Load an existing PyTorch gsplat extension if CUDA toolkit is unavailable."""

import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
from gsplat.cuda import _backend


def ensure_extension():
    if _backend._C is not None:
        return {"source": "gsplat default", "torch": torch.__version__}
    cuda = torch.version.cuda
    if cuda is None:
        raise RuntimeError("PyTorch has no CUDA runtime")
    version = f"py{sys.version_info.major}{sys.version_info.minor}_cu{cuda.replace('.', '')}"
    path = Path.home() / ".cache/torch_extensions" / version / "gsplat_cuda/gsplat_cuda.so"
    if not path.is_file():
        raise RuntimeError(f"CUDA toolkit missing and cached extension unavailable: {path}")
    spec = importlib.util.spec_from_file_location("gsplat_cuda", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load cached extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CameraModelType"):
        raise RuntimeError("cached extension does not expose expected gsplat API")
    _backend._C = module
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"source": str(path), "sha256": digest, "torch": torch.__version__, "cuda": cuda}
