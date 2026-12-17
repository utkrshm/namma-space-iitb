"""Write auditorium/meta.json for a finished scene.sog, upload scene.sog + meta.json, then add the scene to the live index.json.
Usage: finalize.py <scene.sog> <splat count>"""
import json, os, shutil, subprocess, sys, urllib.request
from pathlib import Path
D = Path("/home/utkarsh/final_capture/deploy/auditorium"); sog, count = Path(sys.argv[1]), int(sys.argv[2])
if sog.resolve() != (D / "scene.sog").resolve(): shutil.copy(sog, D / "scene.sog")
m = json.load(open("/home/utkarsh/final_capture/viewer/final_fixed/meta.json"))
m.update(id="auditorium", title="Auditorium"); m["splat"].update(bytes=(D / "scene.sog").stat().st_size, count=count)
m["video"].update(bytes=(D / "capture.mp4").stat().st_size, width=720, height=1280)
(D / "meta.json").write_text(json.dumps(m, indent=1))
def put(key, path, ct):
    subprocess.run(["npx", "wrangler", "r2", "object", "put", f"gausswalk-scenes/{key}", "--file", str(path), "--content-type", ct, "--remote"], cwd="/home/utkarsh/web-viewer", check=True, capture_output=True)
    print("uploaded", key, flush=True)
put("auditorium/scene.sog", D / "scene.sog", "application/octet-stream"); put("auditorium/meta.json", D / "meta.json", "application/json")
idx = json.loads(subprocess.run(["curl", "-sf", "https://gausswalk.pages.dev/assets/index.json?nocache=" + str(os.getpid())], capture_output=True, check=True).stdout)
entry = {"id": "auditorium", "title": "Auditorium", "poster": "auditorium/poster.jpg", "splat_bytes": m["splat"]["bytes"], "splat_count": count,
         "video_duration_s": m["video"]["duration_s"], "pose_count": m["poses"]["count"]}
idx["scenes"] = [entry] + [s for s in idx["scenes"] if s["id"] != "auditorium"]
p = D.parent / "index.live.json"; p.write_text(json.dumps(idx, indent=1)); put("index.json", p, "application/json")
print("live scenes:", [s["title"] for s in idx["scenes"]])
