import numpy as np

from src.splatting.snapshot import choose, segments


def test_cut_jump_and_missing_landmarks():
    names = [f"0/{i:05d}.jpg" for i in range(30)]
    centers = np.arange(30, dtype=float)[:, None]
    centers[10:] += 100
    shared = np.full((30, 30), 300)
    shared[19, 20] = shared[20, 19] = 0

    runs = segments(names, centers, shared)
    assert runs == [list(range(start, start + 10)) for start in (0, 10, 20)]
    assert choose(names, runs, shared) == []


def test_only_supported_join_selected():
    names = [f"{i // 10}/{i:05d}.jpg" for i in range(30)]
    runs = [list(range(start, start + 10)) for start in (0, 10, 20)]
    shared = np.zeros((30, 30), dtype=int)
    shared[10:13, :3] = 350
    shared[20:, 10] = 500

    assert choose(names, runs, shared + shared.T) == runs[:2]
