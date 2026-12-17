"""Three architecture pages (HTML) of the capture-to-navigation pipeline; rendered to PNG with headless Chrome.

Render: google-chrome --headless=new --window-size=1500,3200 --screenshot=out.png file://.../flowN.html, then crop."""
import html
from pathlib import Path

OUT = Path(__file__).parent
CSS = """
body{margin:0;background:#f6f5f1;font-family:'Noto Sans',sans-serif;color:#1d1d1b;width:1500px}
.page{padding:36px 44px 40px}
h1{font-size:34px;margin:0 0 4px} .sub{font-size:17px;color:#555;margin-bottom:16px}
.legend{display:flex;gap:18px;font-size:15px;margin-bottom:22px;flex-wrap:wrap}
.legend span{display:flex;align-items:center;gap:6px} .sw{width:18px;height:18px;border-radius:4px;display:inline-block}
.row{display:flex;gap:18px;justify-content:center;align-items:stretch}
.box{flex:1;max-width:1100px;border-radius:10px;padding:11px 15px;border:2px solid;background:#fff;box-shadow:0 1px 2px #0001}
.box .t{font-weight:700;font-size:18px} .box .s{font-size:13px;color:#666;font-family:'DejaVu Sans Mono',monospace;margin-top:1px}
.box .d{font-size:15px;margin-top:5px;line-height:1.35}
.box .n{font-size:15px;margin-top:5px;font-weight:700;color:#0b5}
.gen{border-color:#3b6fd6;background:#eef3fd} .app{border-color:#d89614;background:#fdf5e4}
.man{border-color:#c8442c;background:#fcebe7} .chk{border-color:#8a8a8a;background:#f1f1f1;border-style:dashed}
.io{border-color:#2f8f5b;background:#e8f5ee} .rej{border-color:#999;background:#fafafa;border-style:dashed;color:#777}
.arrow{text-align:center;font-size:30px;line-height:34px;color:#555;height:34px}
.cols{display:flex;gap:22px;align-items:flex-start} .col{flex:1;display:flex;flex-direction:column}
.colh{font-size:20px;font-weight:700;text-align:center;margin-bottom:8px;color:#333}
.next{margin-top:18px;font-size:16px;color:#555;text-align:right}
"""
LEGEND = """<div class="legend">
<span><i class="sw" style="background:#e8f5ee;border:2px solid #2f8f5b"></i>data in / out</span>
<span><i class="sw" style="background:#eef3fd;border:2px solid #3b6fd6"></i>core stage (every capture)</span>
<span><i class="sw" style="background:#fdf5e4;border:2px solid #d89614"></i>optional stage (used when its input or condition is present)</span>
<span><i class="sw" style="background:#f1f1f1;border:2px dashed #8a8a8a"></i>quality check</span></div>"""


def box(kind, title, script="", what="", num=""):
    e = html.escape
    return (f'<div class="box {kind}"><div class="t">{e(title)}</div>' + (f'<div class="s">{e(script)}</div>' if script else "")
            + (f'<div class="d">{e(what)}</div>' if what else "") + (f'<div class="n">{e(num)}</div>' if num else "") + "</div>")


def row(*boxes):
    return '<div class="row">' + "".join(boxes) + "</div>"


A = '<div class="arrow">&#8595;</div>'


def page(n, title, sub, body, nxt=""):
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body><div class='page'>"
            f"<h1>{n}/3 &nbsp;{html.escape(title)}</h1><div class='sub'>{html.escape(sub)}</div>{LEGEND}{body}"
            + (f"<div class='next'>{html.escape(nxt)}</div>" if nxt else "") + "</div></body></html>")


p1 = A.join([
    row(box("io", "Phone video", "video.mp4", "One continuous walk through the space; any phone, portrait or landscape", ""),
        box("app", "Device tracking log (optional)", "track.json", "Per-frame phone pose and gravity from ARCore / ARKit. Used only as a local motion, gravity and scale prior", "")),
    row(box("gen", "Keyframe selection", "spacegen ingest", "Sharpest frame per motion step, no gap over 0.75 s; frame ids and timestamps kept", "keyframes + frames.json")),
    row(box("gen", "Features and image retrieval", "spacegen sfm features  ·  poses/sfm_match.py", "ALIKED + LightGlue on temporal neighbours (window 8); DINOv2 retrieval for revisits (top 10, similarity >= 0.4)", "")),
    row(box("gen", "Neighbour-supported pairs", "poses/gpu_db.py", "Keep a retrieval pair only if nearby frames also match; one verified COLMAP database", ""),
        box("gen", "Focal calibration", "poses/calib.py  ->  recal.py", "Small solve on a well-textured run of keyframes gives the focal length; applied to all frames, pairs re-verified", "calibrated intrinsics")),
    row(box("gen", "False loop-closure filter", "poses/rel_rot.py  ->  rot_filter.py", "Rotation chain from sequential pairs; drop retrieval pairs whose relative rotation disagrees (repetitive corridors)", "")),
    row(box("gen", "Global solve on GPU", "poses/gpu_solve.py  (CUDA pycolmap)", "Global positioning of every keyframe in one connected model", "sparse model")),
    row(box("app", "Device motion prior", "poses/probe.py  ->  motion_prior.py", "Phone motion between neighbouring frames as soft constraints (needs the tracking log)", ""),
        box("app", "Floor-level terms", "poses/prep.py", "Cameras on the same floor share a height; for buildings with level floors", "")),
    row(box("app", "Joint refinement (Ceres, C++)", "poses/fit_height.cpp  ->  fit_smooth.cpp  ->  export_smooth.py", "Reprojection + device motion + level floors + smooth vertical speed; removes drift and bent floors. Without a tracking log the global-solve model is used directly", "refined model")),
    row(box("io", "Posed keyframes", "poses/promote.py", "Installed as the SfM result; images undistorted", "camera poses, intrinsics, sparse 3D points"),
        box("chk", "Geometry checks", "poses/checks/", "Reprojection error, floor levelness, gravity agreement, coverage over time", "")),
])
p2 = A.join([
    row(box("io", "Posed keyframes", "from page 1", "Cameras + sparse points", "")),
    row(box("gen", "Extra keyframes", "keyframes/double.py", "Middle video frame of every keyframe gap, posed by PnP against both neighbours", "about 2x the training views")),
    row(box("gen", "Single-image depth", "spacegen depth (Depth Anything V2)", "Dense but relative; scale fitted to SfM points", ""),
        box("gen", "Multi-view depth", "depth/export.py -> mvsa.py (MVSAnywhere)", "Posed multi-view depth for every frame", ""),
        box("gen", "Glass depth", "depth/silica.py (SILICA)", "Depth on glass and reflective surfaces, every 4th frame", "")),
    row(box("gen", "Depth fusion", "depth/fuse_mvsa.py", "One depth per pixel: multi-view first, glass, then aligned single-image; multi-view consistency; source map kept", "one fused depth map per frame")),
    row(box("gen", "Training inputs", "splat/prepare.py  ·  prepare_mvsa.py", "720x1280 frames, poses, depth priors, initial Gaussians from SfM points", ""),
        box("app", "Floor-consistent poses", "poses/poses_corrected.py", "With floor-level terms: in-between frames follow their nearest refined keyframe", "")),
    row(box("gen", "Splat training (gsplat)", "splat/train_fast.py", "Single block, 12 epochs, batch 4, depth prior, Gaussian cap 8 M, MCMC relocation off", "")),
    row(box("gen", "Per-camera pose and exposure fix", "splat/pose_refine.py", "Each camera re-aligned against the frozen splat; per-frame exposure fitted", "refined poses")),
    row(box("gen", "Fine-tune", "splat/train_refine.py", "4 epochs: refined poses, warm-restart learning rate, needle penalty, more samples from high-error frames", "")),
    row(box("io", "Splat checkpoint", "checkpoint.pt", "3D Gaussians with colour", ""),
        box("chk", "Evaluation", "checks/", "PSNR on held-out frames, edge sharpness, before/after renders", "")),
])
mesh = A.join([
    row(box("gen", "Near TSDF", "mesh/mesh_mvsa_fx.py", "4 cm voxels, depth <= 3 m", ""), box("gen", "Far TSDF", "mesh/mesh_mvsa.py", "4 cm voxels, depth <= 6 m", "")),
    row(box("gen", "Combine", "mesh/combine.py", "Far triangles only where no near surface within 0.35 m", "<= 2 M triangles")),
    row(box("gen", "Carve double walls", "mesh/edit/carve.py", "Triangles that fused-depth rays pass through are removed", "")),
    row(box("gen", "Clear the walking path", "mesh/edit/body_clear.py", "Nothing within 0.30 m of any camera", "")),
    row(box("app", "Door panels", "mesh/edit/door.py -> add_door.py", "Closed doors the walker must not pass: panel fitted to a doorway outlined in one frame", "collision mesh")),
])
labels = A.join([
    row(box("gen", "Detect places", "labels/build_requests.py -> worker.py", "Vision-language model (Qwen via vLLM) on keyframes, with a configurable category list", "")),
    row(box("gen", "Place in 3D", "labels/build_pois.py", "Triangulate boxes across views, cluster per category", "")),
    row(box("gen", "Second look", "labels/verify_requests.py", "Clear boxed crops; the model's description confirms the category", "")),
    row(box("gen", "Clean", "labels/clean_pois.py", "Sign text sets the category, merge duplicates, evidence minimums, thumbnails", "labelled places")),
])
splat = A.join([
    row(box("io", "Splat checkpoint", "from page 2", "", "")),
    row(box("gen", "Remove needles", "viewer/streaks_all.py", "Drop visible Gaussians with longest axis > 20 cm and > 6x the middle one", "")),
])
p3 = ("<div class='cols'>" + f"<div class='col'><div class='colh'>Collision mesh</div>{mesh}</div>"
      + f"<div class='col'><div class='colh'>Labels</div>{labels}</div>" + f"<div class='col'><div class='colh'>Splat</div>{splat}</div></div>"
      + A + A.join([
          row(box("gen", "Scene bundle", "viewer/export_scene_to.py  ·  repack_glb.py", "Splat, floor-frame GLB collider, navigation graph, walkable grid, minimap, labels, video", "")),
          row(box("gen", "Compress", "splat-transform -g 0 -H 3", "SOG splat for the web", ""),
              box("chk", "Walk test", "browser check", "Route to a label planned, walked and reached in the real viewer", "")),
          row(box("gen", "Publish", "viewer/upload.sh -> finalize.py", "Scene files to object storage, then the scene list", "")),
          row(box("io", "Web viewer", "", "Photoreal walkthrough, label search, obstacle-aware routing", "")),
      ]))

pages = [("Video to camera poses", "Keyframes, matching, false loop-closure filtering, global solve, optional refinement with device motion", p1, "continues: posed keyframes -> page 2"),
         ("Extra frames, depth and the splat", "Denser views, fused depth, single-block training, pose fix, fine-tune", p2, "continues: splat checkpoint -> page 3"),
         ("Collision mesh, labels and the web scene", "Three branches from the same poses and depth, joined in one scene bundle", p3, "")]
for i, (t, s, b, nx) in enumerate(pages, 1):
    (OUT / f"flow{i}.html").write_text(page(i, t, s, b, nx))
print("written")
