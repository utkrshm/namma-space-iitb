"""Pinned model provenance and resumable asset installation for setup.sh."""

import argparse
import json
import os
import urllib.request
from pathlib import Path

HF_MODELS = {
    "dinov2": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
    "da2": (
        "depth-anything/Depth-Anything-V2-Small-hf",
        "5426e4f0f36572d16453bbda7a8389317b1bef99",
    ),
    "silica": ("rtarun1/silica-v1-0", "3693a39c430a5f3ad9e5655ec9dcb0aef764668f"),
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
MVSA_COMMIT = "5bd49bba0992aa56060e1aa3bb40b2150b04726f"
DINOV2_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
MVSA_URL = (
    "https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt"
)


def download_assets(root: Path, local_only=False):
    """Reuse the HF cache and link pinned snapshots instead of duplicating weights."""
    from huggingface_hub import snapshot_download
    from lightglue import ALIKED, LightGlue

    root.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision) in HF_MODELS.items():
        destination = root / name
        if destination.is_symlink() and destination.exists():
            # Keep an already provisioned snapshot or an explicitly reused local
            # checkpoint (including directories outside the Hugging Face cache).
            continue
        if destination.exists() and not destination.is_symlink():
            raise FileExistsError(
                f"{destination} is not a managed snapshot link; move it or set MAKE_TWIN_WEIGHTS"
            )
        override = os.environ.get(
            f"MAKE_TWIN_{name.upper().replace('.', '_').replace('-', '_')}_CHECKPOINT"
        )
        if override:
            snapshot = Path(override).expanduser().resolve()
            if not snapshot.is_dir():
                raise FileNotFoundError(snapshot)
        else:
            snapshot = Path(
                snapshot_download(
                    repo,
                    revision=revision,
                    local_files_only=local_only,
                    ignore_patterns=["*.bin", "*.msgpack", "*.h5", "*.onnx", "*.tflite"]
                    + ([".gitattributes", "LICENSE", "README.md"] if local_only else []),
                )
            )
        if destination.is_symlink():
            if destination.resolve() == snapshot.resolve():
                continue
            destination.unlink()
        destination.symlink_to(snapshot, target_is_directory=True)

    # LightGlue's official constructors populate their expected torch.hub cache.
    # No GPU is allocated; the same defaults are used by the SfM implementation.
    ALIKED(model_name="aliked-n16").eval()
    LightGlue(features="aliked").eval()

    if not local_only:
        import torch

        # MVSA's hero checkpoint includes these parameters, so no redundant
        # DINOv2 pretrained weights are needed, only the pinned architecture code.
        torch.hub.load(DINOV2_REPO, "dinov2_vitb14", pretrained=False, trust_repo=True)

    mvsa = root / "mvsanywhere"
    mvsa.mkdir(exist_ok=True)
    checkpoint = mvsa / "mvsanywhere_hero.ckpt"
    if not checkpoint.exists():
        existing = os.environ.get("MAKE_TWIN_MVSA_CHECKPOINT")
        if existing:
            existing = Path(existing).expanduser().resolve()
            if not existing.is_file():
                raise FileNotFoundError(existing)
            checkpoint.symlink_to(existing)
        elif local_only:
            raise FileNotFoundError(f"Set MAKE_TWIN_MVSA_CHECKPOINT or download {MVSA_URL}")
        else:
            temporary = checkpoint.with_suffix(".ckpt.part")
            urllib.request.urlretrieve(MVSA_URL, temporary)
            temporary.replace(checkpoint)
    provenance = {
        "huggingface": HF_MODELS,
        "mvsanywhere": {"checkpoint": MVSA_URL, "code_commit": MVSA_COMMIT},
        "mvsanywhere_dinov2_code": DINOV2_REPO,
        "aliked": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth",
        "lightglue": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth",
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=Path(os.environ.get("MAKE_TWIN_WEIGHTS", "weights"))
    )
    parser.add_argument(
        "--local-only", action="store_true", help="Do not download HF or MVSA weights"
    )
    args = parser.parse_args()
    download_assets(args.weights, local_only=args.local_only)
