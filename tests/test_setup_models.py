from src.models import ModelPaths, get_model_paths


def test_model_paths_use_project_relative_defaults(tmp_path):
    paths = get_model_paths(tmp_path)

    assert paths == ModelPaths(tmp_path / "weights", tmp_path / "model-code")
    assert paths.weights("dinov2") == tmp_path / "weights" / "dinov2"
    assert paths.code("mvsanywhere") == tmp_path / "model-code" / "mvsanywhere"


def test_model_paths_honor_environment_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("MAKE_TWIN_WEIGHTS", str(tmp_path / "assets"))
    monkeypatch.setenv("MAKE_TWIN_MODEL_CODE", str(tmp_path / "sources"))

    paths = get_model_paths(tmp_path)

    assert paths.root == tmp_path / "assets"
    assert paths.code_root == tmp_path / "sources"


def test_default_model_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    expected = Path(__file__).resolve().parents[1]
    assert get_model_paths().root == expected / "weights"


def test_all_dependencies_main_and_freeze_matches_installed_closure():
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    from src.models.freeze import dependency_closure

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    assert not project.get("dependency-groups")
    closure = dependency_closure(project["project"]["dependencies"])
    requirements = (root / "requirements.txt").read_text()
    assert "uv pip freeze --python" in requirements
    assert "uv export" not in requirements
    frozen = {
        canonicalize_name(Requirement(line).name)
        for line in requirements.splitlines()
        if line and not line.startswith(("#", "--"))
    }
    assert closure == frozen
    assert "lpips" not in frozen
    assert {"tqdm", "open3d", "einops", "ninja", "triton", "pytest", "ruff"} <= frozen


def test_setup_does_not_prune_shared_environment():
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "setup.sh").read_text()
    assert "UV_PROJECT_ENVIRONMENT" in script
    assert 'ENVIRONMENT="$ROOT/.venv"' in script
    assert 'uv pip install --python "$PYTHON"' in script
    assert 'uv pip install --python "$PYTHON" --no-deps --editable "$ROOT"' in script
    assert "uv sync --" not in script


def test_asset_converter_is_only_direct_node_dependency():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    package = json.loads((root / "package.json").read_text())
    locked = json.loads((root / "package-lock.json").read_text())
    dependencies = package["dependencies"]
    assert locked["packages"][""]["dependencies"] == dependencies
    assert dependencies == {"@playcanvas/splat-transform": "1.6.0"}
    assert not (root / "src/web").exists()
    assert not any(
        p.suffix in {".ts", ".js", ".mjs", ".css", ".html", ".map"}
        for p in (root / "src").rglob("*")
    )


def test_install_guard_rejects_shared_package_replacements(tmp_path):
    import importlib.metadata as metadata

    import pytest

    from src.models.install_check import check_install

    requirements = tmp_path / "requirements.txt"
    requirements.write_text(f"numpy=={metadata.version('numpy')}\n")
    check_install(requirements)
    requirements.write_text("numpy==0.0\n")
    with pytest.raises(RuntimeError, match="Refusing to replace shared dependencies"):
        check_install(requirements)


def test_actual_source_imports_have_declared_dependencies():
    import ast
    import sys
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())
    declared = {
        canonicalize_name(Requirement(item).name) for item in project["project"]["dependencies"]
    }
    distributions = {
        "cv2": "opencv-python-headless",
        "PIL": "pillow",
        "huggingface_hub": "huggingface-hub",
        "skimage": "scikit-image",
        "yaml": "pyyaml",
    }
    local = {"src"}
    imported = set()
    for path in (root / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    # MVSA is the explicitly pinned official source checkout installed by setup.sh,
    # not a separately published Python distribution.
    third_party = imported - sys.stdlib_module_names - local - {"mvsanywhere"}
    missing = {
        module
        for module in third_party
        if canonicalize_name(distributions.get(module, module)) not in declared
    }
    assert not missing, f"Source imports need main dependencies: {sorted(missing)}"


def test_silica_modern_pipeline_real_components(tmp_path):
    """Exercise the actual port with tiny real diffusers/transformers components.

    This checks runtime APIs/numerics, not trained model quality. No network/GPU.
    """
    import numpy as np
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    from src.models.silica import SILICA

    tokenizer = CLIPTokenizer(
        vocab={"<|startoftext|>": 0, "<|endoftext|>": 1},
        merges=[],
        model_max_length=8,
    )
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=2,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=8,
            bos_token_id=0,
            eos_token_id=1,
        )
    )
    vae = AutoencoderKL(
        block_out_channels=(32, 32),
        down_block_types=("DownEncoderBlock2D",) * 2,
        up_block_types=("UpDecoderBlock2D",) * 2,
        latent_channels=4,
        norm_num_groups=8,
    )
    unet = UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=8,
        attention_head_dim=4,
        norm_num_groups=8,
        class_embed_type="projection",
        projection_class_embeddings_input_dim=4,
    )
    pipeline = SILICA(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=DDIMScheduler(steps_offset=1, clip_sample=False),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    # Keep CPU smoke tests economical on large-core shared hosts.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        output = pipeline(
            x0=torch.zeros(2, 3, 32, 40),
            task_emb=torch.zeros(2, 4),
            prompt=["", ""],
            timesteps=[999],
            processing_res=32,
            output_type="np",
            generator=torch.Generator().manual_seed(42),
        ).images
    finally:
        torch.set_num_threads(threads)
    assert output.shape == (2, 32, 40, 3)
    assert np.isfinite(output).all()
    assert output.min() >= 0 and output.max() <= 1


def test_mvsanywhere_modern_kornia_compatibility():
    import os
    from pathlib import Path

    import pytest
    import torch

    from src.models.mvsanywhere import import_mvsanywhere

    source = os.environ.get("MAKE_TWIN_TEST_MVSA_REPO")
    if not source:
        pytest.skip("Set MAKE_TWIN_TEST_MVSA_REPO to exercise real upstream source")
    source = Path(source)
    path = source / "src/mvsanywhere/utils/geometry_utils.py"
    original = path.read_bytes()
    original_script = torch.jit.script
    module = import_mvsanywhere(source)
    from mvsanywhere.utils.geometry_utils import NormalGenerator

    assert module.MVSAnywhereInference is not None
    # Constructor previously failed compiling Kornia 0.9's gaussian kernel.
    normal = NormalGenerator(16, 16)
    assert isinstance(normal, torch.nn.Module)
    assert torch.jit.script is original_script
    assert path.read_bytes() == original
