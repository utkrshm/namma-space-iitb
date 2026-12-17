"""Resumable GPU feature + matching pass that fills the exact caches solve_cameras reads."""
import json, time
from pathlib import Path
import numpy as np
from spacegen.config import SfmConfig
from spacegen.contracts import write_atomic, write_text_atomic
from spacegen.sfm.features import extract_features, load_features, global_descriptors, build_pairs, match_pairs

R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
frames_dir, out = R / "frames", R / "sfm"
cache = out / "features"
config = SfmConfig()
names = [f["name"] for f in json.loads((frames_dir / "frames.json").read_text())["frames"]]
dev = "cuda:0"
t0 = time.time()
extract_features(frames_dir / "images", names, cache, config, dev)
print(f"features done {time.time()-t0:.0f}s", flush=True)
features = load_features(cache, names)
desc = global_descriptors(frames_dir / "images", names, cache, config, dev)
pairs = build_pairs(desc, config)
kinds = {k: sum(p[2] == k for p in pairs) for k in ("sequential", "retrieval")}
print("pairs", len(pairs), kinds, flush=True)
CH = 4000
chunks = [pairs[k:k + CH] for k in range(0, len(pairs), CH)]
for k, chunk in enumerate(chunks):
    d = cache / "chunks" / f"{k:03d}"
    d.mkdir(parents=True, exist_ok=True)
    s = time.time()
    match_pairs(d, features, chunk, config, dev)  # cached per chunk when pairs.json exists
    print(f"chunk {k+1}/{len(chunks)} {time.time()-s:.0f}s total {time.time()-t0:.0f}s", flush=True)
matches, listing = {}, []
for k in range(len(chunks)):
    d = cache / "chunks" / f"{k:03d}"
    listing += json.loads((d / "pairs.json").read_text())
    with np.load(d / "matches.npz") as z:
        for key in z.files:
            matches[key] = z[key]
write_atomic(cache / "matches.npz", lambda s: np.savez(s, **matches))
write_text_atomic(cache / "pairs.json", json.dumps(listing) + "\n")
print("merged", len(listing), "pairs;", len(matches), "accepted. MATCH_DONE", flush=True)
