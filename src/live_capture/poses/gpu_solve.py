"""Phase 2: one globally connected GPU global-mapping solve (CUDA pycolmap), instrumented. Run with the micromamba python."""
import json, os, subprocess, sys, threading, time
from pathlib import Path
import pycolmap

R = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture")
work = R / "sfm_gpu"; db = Path(os.environ.get("SFM_DB", work / "database.db")); images = R / "frames/images"
tag = sys.argv[1] if len(sys.argv) > 1 else "run1"
budget = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
per_view = int(sys.argv[3]) if len(sys.argv) > 3 else 100
backend = sys.argv[4] if len(sys.argv) > 4 else "CERES"
outdir = work / f"sparse_{tag}"; outdir.mkdir(exist_ok=True)
assert pycolmap.has_cuda
pycolmap.logging.minloglevel = 0; pycolmap.logging.alsologtostderr = True; pycolmap.logging.verbose_level = 1
NT = 26
o = pycolmap.GlobalPipelineOptions(); o.num_threads = NT; o.random_seed = 0; o.multiple_models = True
m = o.mapper; m.num_threads = NT; m.random_seed = 0
gp = m.global_positioning; gp.use_gpu = True; gp.gpu_index = "0"
ba = m.bundle_adjustment; ba.print_summary = True
ba.backend = getattr(pycolmap.BundleAdjustmentBackend, backend)
ba.ceres.use_gpu = True; ba.ceres.gpu_index = "0"; ba.ceres.auto_select_solver_type = True
ba.ceres.max_num_images_direct_sparse_gpu_solver = 6000  # default 4000 < 4808 images would silently use the CPU iterative solver
ba.ceres.solver_options.num_threads = NT; ba.ceres.solver_options.minimizer_progress_to_stdout = True
m.ba_gpu_index = "0"; m.keep_max_num_tracks = budget; m.track_required_tracks_per_view = per_view
gponly = len(sys.argv) > 5 and sys.argv[5] == "gponly"
if gponly: m.skip_bundle_adjustment = True; m.skip_retriangulation = True
cfg = {"gponly": gponly, "tag": tag, "budget": budget, "per_view": per_view, "backend": backend, "threads": NT}
print("CONFIG", json.dumps(cfg), flush=True)

samples = []; stop = False
def sampler():
    prev = None
    while not stop:
        g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
        cpu = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        busy = None
        if prev: d = [a - b for a, b in zip(cpu, prev)]; busy = 100 * (1 - (d[3] + d[4]) / max(sum(d), 1))
        prev = cpu
        rss = int([l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1]) / 1e6
        samples.append((round(time.time() - t0), int(g[0]), int(g[1]), None if busy is None else round(busy), round(rss, 1)))
        with open(work / f"samples_{tag}.csv", "a") as fh: fh.write(",".join(map(str, samples[-1])) + "\n")
        time.sleep(5)
t0 = time.time(); th = threading.Thread(target=sampler, daemon=True); th.start()
status = "ok"
try:
    models = pycolmap.global_mapping(db, images, outdir, o)
except Exception as e:
    status = f"{type(e).__name__}: {e}"; models = {}
stop = True; wall = time.time() - t0
res = {"config": cfg, "status": status, "wall_s": wall, "models": {k: v.num_reg_images() for k, v in models.items()},
       "gpu_util_max": max((s[1] for s in samples), default=0), "gpu_mem_max_mib": max((s[2] for s in samples), default=0),
       "cpu_busy_mean": sum(s[3] or 0 for s in samples) / max(len(samples), 1), "peak_rss_gb": max((s[4] for s in samples), default=0)}
for k, v in models.items():
    (outdir / str(k)).mkdir(exist_ok=True); v.write(outdir / str(k))
json.dump({"result": res, "samples": samples}, open(work / f"solve_{tag}.json", "w"))
print("SOLVE_DONE", json.dumps(res), flush=True)
