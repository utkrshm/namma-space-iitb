"""Shared loading for the manual mesh edits: deployed mesh and cameras in the viewer's floor frame (metres, z up)."""
import json, pickle
from pathlib import Path
import numpy as np, open3d as o3d
F = Path("/home/utkarsh/final_capture"); SCENE = F / "viewer/final_capture"
nav = json.load(open(SCENE / "nav_bundle.json")); T = nav["transforms"]["world_to_floor"]
ROT, ORIGIN = np.array(T["rotation"]), np.array(T["origin"])
def to_floor(p): return (np.asarray(p) - ORIGIN) @ ROT.T
def load_mesh(path=F / "mesh/combined/mesh_2m.ply"):
    m = o3d.io.read_triangle_mesh(str(path)); V = to_floor(np.asarray(m.vertices)); return m, V, np.asarray(m.triangles)
def cameras():
    data = pickle.load(open(F / "fusion/solution.pkl", "rb")); c2w = np.array([c[1] for c in data["cameras"]])
    names = [Path(p).name for p in data["paths"]]
    fr = {f["name"]: f for f in json.load(open("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/frames.json"))["frames"]}
    t = np.array([fr[n].get("timestamp_s", fr[n].get("t", 0)) for n in names], float)
    Rf = ROT @ c2w[:, :3, :3]
    return to_floor(c2w[:, :3, 3]), Rf, t, names
pois = json.load(open(SCENE / "pois.json"))["pois"]
