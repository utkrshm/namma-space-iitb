"""Compare two COLMAP models of the same images (e.g. CPU and GPU runs).

  python compare_models.py A/sparse/0 B/sparse/0

Aligns B to A with a similarity transform fitted to the shared camera centres (Umeyama), then
reports camera rotation and centre differences. Centre differences are given in A's units and as
a percentage
of A's scene size (the median camera distance from the centroid), because SfM units are arbitrary.
"""

import json
import sys

import numpy as np
import pycolmap


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.eye(3)
    sign[2, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ sign @ vt
    scale = np.trace(np.diag(sig) @ sign) / s.var(0).sum()
    return scale, rotation, mu_d - scale * rotation @ mu_s


def poses(model):
    out = {}
    for image in model.images.values():
        if image.has_pose:
            world_to_cam = image.cam_from_world()
            out[image.name] = (world_to_cam.rotation.matrix(), image.projection_center())
    return out


def main():
    a, b = pycolmap.Reconstruction(sys.argv[1]), pycolmap.Reconstruction(sys.argv[2])
    pa, pb = poses(a), poses(b)
    names = sorted(set(pa) & set(pb))
    ca = np.array([pa[n][1] for n in names])
    cb = np.array([pb[n][1] for n in names])
    scale, rotation, shift = umeyama(cb, ca)

    centre_err = np.linalg.norm((scale * (rotation @ cb.T)).T + shift - ca, axis=1)
    rot_err = []
    for n in names:
        # cam_from_world of B, expressed in A's world: R_b @ R^T
        relative = pa[n][0] @ (pb[n][0] @ rotation.T).T
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))
    rot_err = np.array(rot_err)
    size = np.median(np.linalg.norm(ca - ca.mean(0), axis=1))
    result = {
        "registered": [len(pa), len(pb)],
        "shared": len(names),
        "points": [a.num_points3D(), b.num_points3D()],
        "mean_reprojection_px": [
            a.compute_mean_reprojection_error(),
            b.compute_mean_reprojection_error(),
        ],
        "cameras": [[list(np.round(c.params, 3)) for c in m.cameras.values()] for m in (a, b)],
        "rotation_deg": {
            "median": float(np.median(rot_err)),
            "p95": float(np.percentile(rot_err, 95)),
            "max": float(rot_err.max()),
        },
        "centre_pct_of_scene": {
            "median": float(np.median(centre_err) / size * 100),
            "p95": float(np.percentile(centre_err, 95) / size * 100),
            "max": float(centre_err.max() / size * 100),
        },
        "sim3_scale": float(scale),
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
