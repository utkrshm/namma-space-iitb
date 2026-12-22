"""Geometry-preserving luminance transforms for the low-light SfM experiment (BGR uint8)."""

import cv2
import numpy as np

LOW_LIGHT_METHODS = ("original", "gamma", "clahe")
_GAMMA = np.rint(255 * (np.arange(256) / 255) ** 0.60).astype(np.uint8)


def enhance_low_light(image: np.ndarray, method: str) -> np.ndarray:
    """Apply fixed gamma lift or capped local contrast without changing the pixel grid."""
    if method == "original":
        return image
    if method not in LOW_LIGHT_METHODS:
        raise ValueError(f"Unknown low-light method: {method}")

    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0]
    if method == "gamma":
        ycc[:, :, 0] = cv2.LUT(y, _GAMMA)
    else:
        ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
