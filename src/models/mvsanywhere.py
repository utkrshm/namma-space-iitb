"""Import the pinned official MVSA source without changing shared source/dependencies."""

import importlib.util
import sys
import types
from pathlib import Path

from .assets import DINOV2_REPO


def import_mvsanywhere(repo: Path):
    """Return upstream hubconf, retaining all inference math but not legacy TorchScript.

    Upstream utilities TorchScript Kornia filters at import/construction time.
    Kornia 0.9 uses Python constructs unsupported by TorchScript. Run the affected
    upstream utility/loss modules as ordinary Python instead; do not globally disable
    TorchScript, patch torch/kornia, edit another worker's checkout, or downgrade.
    """
    repo = Path(repo).resolve()
    source = repo / "src/mvsanywhere/utils/generic_utils.py"
    if not source.is_file():
        raise FileNotFoundError(f"MVSAnywhere source missing: {source}; run setup.sh")
    for directory in (repo, repo / "src"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))

    modules = {
        "mvsanywhere.utils.generic_utils": source,
        "mvsanywhere.utils.geometry_utils": repo / "src/mvsanywhere/utils/geometry_utils.py",
        "mvsanywhere.losses": repo / "src/mvsanywhere/losses.py",
        "mvsanywhere.modules.vit_modules": repo / "src/mvsanywhere/modules/vit_modules.py",
    }
    for name, source in modules.items():
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__file__ = str(source)
            module.__package__ = name.rsplit(".", 1)[0]
            code = source.read_text().replace("@torch.jit.script\n", "")
            code = code.replace("    @jit.script_method\n", "")
            code = code.replace("jit.ScriptModule", "torch.nn.Module")
            code = code.replace(
                "torch.hub.load('facebookresearch/dinov2', model_name)",
                f"torch.hub.load({DINOV2_REPO!r}, model_name, pretrained=False, trust_repo=True)",
            )
            sys.modules[name] = module
            try:
                exec(compile(code, str(source), "exec"), module.__dict__)
            except BaseException:
                sys.modules.pop(name, None)
                raise

    spec = importlib.util.spec_from_file_location("src_mvsa_hubconf", repo / "hubconf.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
