import cv2
import numpy as np

from spacegen.sfm.features import planar_fraction


def test_planar_fraction_rejects_pair_when_fundamental_fit_errors(monkeypatch):
    def fail(*args, **kwargs):
        raise cv2.error("invalid USAC model")

    monkeypatch.setattr(cv2, "findFundamentalMat", fail)
    points = np.random.default_rng(4).random((20, 2)).astype(np.float32)

    assert planar_fraction(points, points, 2.0) == (0, 1.0)


def test_planar_fraction_handles_too_few_matches_without_opencv():
    points = np.zeros((15, 2), dtype=np.float32)

    assert planar_fraction(points, points, 2.0) == (0, 1.0)
