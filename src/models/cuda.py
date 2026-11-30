"""User-local CUDA compiler for gsplat; never install or change an NVIDIA driver."""

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# Official redistrib_12.6.3.json, matching torch's cu126 build.
COMPONENTS = [
    ("cuda_nvcc", "12.6.85", "840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817"),
    ("cuda_cudart", "12.6.77", "f74689258a60fd9c5bdfa7679458527a55e22442691ba678dcfaeffbf4391ef9"),
    ("cuda_cccl", "12.6.77", "9c3145ef01f73e50c0f5fcf923f0899c847f487c529817daa8f8b1a3ecf20925"),
]


def install_cuda(destination: Path):
    """Download ~52 MB of compiler, runtime headers and CCCL, with SHA256 checks."""
    destination.mkdir(parents=True, exist_ok=True)
    for name, version, digest in COMPONENTS:
        marker = destination / f".{name}-{version}"
        if marker.exists():
            continue
        archive = f"{name}-linux-x86_64-{version}-archive"
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{name}/linux-x86_64/{archive}.tar.xz"
        with tempfile.TemporaryDirectory(dir=destination) as temporary:
            path = Path(temporary) / "component.tar.xz"
            urllib.request.urlretrieve(url, path)
            if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != digest:
                raise RuntimeError(f"CUDA archive checksum mismatch: {url}")
            with tarfile.open(path) as bundle:
                bundle.extractall(temporary, filter="data")
            shutil.copytree(Path(temporary) / archive, destination, dirs_exist_ok=True)
        marker.touch()
    if not (destination / "lib64").exists():
        (destination / "lib64").symlink_to("lib", target_is_directory=True)


def configure_cuda(project_root: Path | None = None):
    """Call before importing torch's CUDA extension loader (e.g. before gsplat)."""
    from .registry import get_model_paths

    cuda = get_model_paths(project_root).code("cuda")
    if "CUDA_HOME" not in os.environ and (cuda / "bin/nvcc").is_file():
        os.environ["CUDA_HOME"] = str(cuda.resolve())
        os.environ["PATH"] = f"{cuda.resolve() / 'bin'}:{os.environ.get('PATH', '')}"
    # Ninja's console script resides inside the shared environment, not necessarily PATH.
    import ninja

    os.environ["PATH"] = f"{ninja.BIN_DIR}:{os.environ.get('PATH', '')}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    install_cuda(parser.parse_args().destination)
