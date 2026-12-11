from pathlib import Path


def test_launchers_are_independent_and_share_gpu_lock():
    directory = Path(__file__).parent
    expected = {
        "run_splat.sh": ("train_mcmc.py", "/depth/spacegen/.venv/bin/python"),
        "run_mesh.sh": ("build_rgb_depth_mesh.py", "/spacegen/.venv/bin/python"),
        "run_pois.sh": ("export_object_pois.py", "/spacegen/.venv/bin/python"),
    }

    for filename, (runner, interpreter) in expected.items():
        content = (directory / filename).read_text()
        assert runner in content
        assert interpreter in content
        assert "starting concurrently" in content
        assert "flock" not in content
        assert 'tee -a "$LOG_FILE"' in content
        assert "set -Eeuo pipefail" in content
        assert "PYTORCH_CUDA_ALLOC_CONF" in content

    assert "/home/utkarsh/namma-r2/spacegen/src" in (directory / "run_mesh.sh").read_text()
    assert "/home/utkarsh/r2-wt/integ/spacegen/src" in (directory / "run_pois.sh").read_text()
