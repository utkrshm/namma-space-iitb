"""Scene `final_fixed` ("final - fixed"): the current final_capture scene (fine-tuned splat, cleaned labels) with an edited mesh.
Large unchanged files are hard links; mesh_web.glb, meta.json and the small JSON files are fresh copies.
Usage: make_fixed_scene.py <edited mesh.ply (world frame)>"""
import json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, open3d as o3d
here = Path(__file__).resolve().parent; src = here / "final_capture"; out = here / "final_fixed"; mesh_path = Path(sys.argv[1])
out.mkdir(exist_ok=True)

for f in src.iterdir():
    t = out / f.name
    if f.name in ("mesh_web.glb", "meta.json") or t.exists(): continue
    if f.is_dir(): shutil.copytree(f, t, copy_function=os.link)
    elif f.stat().st_size > 50_000_000: os.link(f, t)
    else: shutil.copy2(f, t)

nav = json.load(open(src / "nav_bundle.json")); T = nav["transforms"]["world_to_floor"]; rot, origin = np.array(T["rotation"]), np.array(T["origin"])
to_floor = np.eye(4); to_floor[:3, :3] = rot; to_floor[:3, 3] = -rot @ origin
mesh = o3d.io.read_triangle_mesh(str(mesh_path)); mesh.transform(to_floor); mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(str(out / "mesh_web.glb"), mesh)
subprocess.run([sys.executable, str(here / "repack_glb.py"), str(out / "mesh_web.glb"), str(out / "mesh_web.glb")], check=True)

meta = json.load(open(src / "meta.json")); meta["id"] = "final_fixed" if "id" in meta else meta.get("id")
meta["title"] = "final - fixed"; meta["mesh"]["faces"] = len(mesh.triangles)
for k in ("poster", "splat", "video"):
    if isinstance(meta.get(k), dict) and "url" in meta[k]: meta[k]["url"] = meta[k]["url"].replace("final_capture/", "")
(out / "meta.json").write_text(json.dumps(meta, indent=1))

idx_path = Path("/home/utkarsh/web-viewer/build/assets/index.json"); idx = json.load(open(idx_path))
entry = next(s for s in idx["scenes"] if s["id"] == "final_capture").copy(); entry.update(id="final_fixed", title="final - fixed", poster="final_fixed/poster.jpg")
idx["scenes"] = [s for s in idx["scenes"] if s["id"] != "final_fixed"]; idx["scenes"].insert(0, entry)
link = idx_path.parent / "final_fixed"
if not link.exists(): link.symlink_to(out)
idx_path.write_text(json.dumps(idx, indent=1)); print("scene final_fixed:", len(mesh.triangles), "mesh faces")
