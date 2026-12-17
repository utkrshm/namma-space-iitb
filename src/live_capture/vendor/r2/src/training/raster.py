"""Resolve gsplat's CUDA extension, including an existing local compiled cache."""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

import torch


def ensure_cuda_extension():
    """Use the installed extension or the standard PyTorch cache for this runtime.

    This never compiles or installs dependencies itself. A missing CUDA toolkit may
    leave gsplat's backend unset even when a compatible cached binary already exists.
    """
    cuda = torch.version.cuda
    if cuda is None:
        raise RuntimeError("gsplat requires a CUDA-enabled PyTorch build")
    cache = Path.home() / ".cache/torch_extensions"
    # Importing _backend invokes torch.utils.cpp_extension.load when a toolkit is
    # visible. Load a cached artifact first to avoid a JIT build/lock on inference.
    backend = sys.modules.get("gsplat.cuda._backend")
    if backend is not None and backend._C is not None:
        return
    expected = f"py{sys.version_info.major}{sys.version_info.minor}_cu{cuda.replace('.', '')}"
    # TORCH_EXTENSIONS_DIR overrides PyTorch's versioned default cache root.
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", cache / expected))
    candidates = [root / "gsplat_cuda/gsplat_cuda.so"]
    for path in candidates:
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location("gsplat_cuda", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load cached gsplat CUDA extension: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "CameraModelType"):
            raise RuntimeError("cached gsplat CUDA extension has an incompatible API")
        # gsplat's real backend checks this supported prebuilt-module name before
        # JIT. Register the actual CUDA binary BEFORE importing that backend.
        # Loading/assigning _C after the import is too late: import already builds.
        sys.modules["gsplat.csrc"] = module
        from gsplat.cuda import _backend

        _backend._C = module
        return
    # An installed wheel may already provide csrc. Do not implicitly launch a
    # multi-minute compiler in a training worker when no warm binary exists.
    try:
        module = importlib.import_module("gsplat.csrc")
    except ImportError as exc:
        raise RuntimeError(
            "gsplat CUDA extension unavailable; precompile it during setup with "
            "CUDA_HOME set (MAX_JOBS=2 python -c 'from gsplat.cuda._backend import _C')"
        ) from exc
    return module
