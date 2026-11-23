"""Check real prediction files, frame identities and old-prior stereo override."""

import argparse
import json

import numpy as np
from paths import configured

DATA = configured("EVAL_DATA")
OUT = configured("EVAL_OUT")


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["old", "exhaustive", "supplied"], default="old")
    args = parser.parse_args()
    if args.track != "old":
        OUT = OUT / "full_runs" / args.track
    manifest = json.loads((OUT / "prediction_manifest.json").read_text())
    stems = {p.stem for p in (DATA / "images").glob("frame_*.jpg")}
    assert len(stems) == 391
    for name, arm in manifest["arms"].items():
        if arm["status"] == "not run":
            continue
        folder = OUT / "predictions" / name
        files = sorted(folder.glob("frame_*.npy"))
        assert len(files) == arm["frame_count"]
        assert {p.stem for p in files} <= stems
        for path in files:
            depth = np.load(path, allow_pickle=False)
            assert depth.dtype == np.float32 and list(depth.shape) == arm["native_grid_hw"], path
            assert np.isfinite(depth).all() and (depth >= 0).all(), path
        print(name, len(files), "files validated", flush=True)
    for path in (OUT / "predictions/own_mvs").glob("frame_*.npy"):
        raw = np.load(path)
        old_path = OUT / "predictions/legacy_wp2" / path.name
        if not old_path.exists():
            continue
        old = np.load(old_path)
        mask = raw > 0
        np.testing.assert_allclose(old[mask], raw[mask], rtol=1e-5, atol=1e-6)
    print("legacy prior preserves measured own-MVS pixels")


if __name__ == "__main__":
    main()
