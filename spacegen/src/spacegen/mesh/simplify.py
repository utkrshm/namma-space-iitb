"""Mesh decimation by vertex clustering (Rossignac & Borrel 1993).

Vertices are grouped by a cubic grid of side ``cell``; each group becomes one vertex at
the members' mean position, with the mean normal and colour. Faces whose corners fall in
fewer than three groups are dropped, as are repeated faces. Coarser than quadric
decimation (layers closer than ``cell`` merge) but needs nothing beyond NumPy.
"""

from __future__ import annotations

import numpy as np


def cluster_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    cell: float,
    normals: np.ndarray | None = None,
    colours: np.ndarray | None = None,
):
    """Clustered ``(vertices, faces, normals, colours)``; normals unit length (or None)."""
    keys = np.floor(np.asarray(vertices, float) / cell).astype(np.int64)
    keys -= keys.min(0)
    size = keys.max(0) + 1
    flat = (keys[:, 0] * size[1] + keys[:, 1]) * size[2] + keys[:, 2]
    _, group, counts = np.unique(flat, return_inverse=True, return_counts=True)
    group = group.ravel()

    def mean(values):
        out = np.zeros((len(counts), values.shape[1]))
        np.add.at(out, group, values)
        return out / counts[:, None]

    new_vertices = mean(vertices)
    new_faces = group[faces]
    distinct = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    new_faces = new_faces[distinct]
    # Repeated faces: the same three corners in any order (keep the first winding).
    _, first = np.unique(np.sort(new_faces, axis=1), axis=0, return_index=True)
    new_faces = new_faces[np.sort(first)]

    new_normals = None
    if normals is not None:
        new_normals = mean(normals)
        new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1, keepdims=True), 1e-12)
    new_colours = None
    if colours is not None:
        new_colours = np.clip(np.round(mean(colours.astype(float))), 0, 255).astype(np.uint8)

    used = np.unique(new_faces)
    remap = np.full(len(new_vertices), -1, np.int64)
    remap[used] = np.arange(len(used))
    if new_normals is not None:
        new_normals = new_normals[used]
    if new_colours is not None:
        new_colours = new_colours[used]
    return new_vertices[used], remap[new_faces], new_normals, new_colours


def decimate_to(
    vertices,
    faces,
    target_faces: int,
    normals=None,
    colours=None,
    start: float = 0.02,
    tolerance=0.1,
):
    """Vertex clustering with the cell size searched (bisection on a log scale) so the face
    count lands within ``tolerance`` of ``target_faces``, or the closest found below it.
    Returns the clustered arrays and the cell size used."""
    if len(faces) <= target_faces:
        return vertices, faces, normals, colours, 0.0
    low, high = start / 4, start
    while len(cluster_vertices(vertices, faces, high)[1]) > target_faces:
        low, high = high, high * 2
    best = None
    for _ in range(14):
        cell = float(np.sqrt(low * high))
        result = cluster_vertices(vertices, faces, cell, normals, colours)
        count = len(result[1])
        if count <= target_faces and (best is None or count > len(best[0][1])):
            best = (result, cell)
        if abs(count - target_faces) <= tolerance * target_faces and count <= target_faces:
            break
        if count > target_faces:
            low = cell
        else:
            high = cell
    if best is None:
        best = (cluster_vertices(vertices, faces, high, normals, colours), high)
    (v, f, n, c), cell = best
    return v, f, n, c, cell
