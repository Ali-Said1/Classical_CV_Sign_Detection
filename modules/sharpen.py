"""
sharpen.py
==========
Gated, edge-thresholded CIE LAB-L* Classical CV unsharp enhancer for mild blur
or post-restoration softness, packaged as a pickle-safe class with detect() and treat().
"""

from typing import Any, Dict, Tuple

import cv2
import numpy as np


class AdaptiveUnsharpEnhancer:
    """
    Gated edge-thresholded unsharp enhancer operating strictly on CIE LAB lightness.

    Measures sharpness on a fixed proxy scale via Laplacian variance so crops of
    different resolutions are evaluated consistently, and suppresses flat-area
    noise amplification using a smooth gradient deadzone.
    """

    def __init__(
        self,
        min_lap_var: float = 300.0,
        proxy_size: int = 48,
        sigma: float = 1.0,
        amount: float = 0.55,
        deadzone: float = 3.0,
        max_delta: float = 18.0,
    ) -> None:
        self.min_lap_var = float(min_lap_var)
        self.proxy_size = int(proxy_size)
        self.sigma = float(sigma)
        self.amount = float(amount)
        self.deadzone = float(deadzone)
        self.max_delta = float(max_delta)

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}."
            )

    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Check whether the normalized proxy lightness Laplacian variance is soft."""
        self._validate_bgr(bgr)
        ps = self.proxy_size
        rz = (
            bgr
            if bgr.shape[:2] == (ps, ps)
            else cv2.resize(bgr, (ps, ps), interpolation=cv2.INTER_AREA)
        )
        luma = cv2.cvtColor(rz, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        lap_var = float(cv2.Laplacian(luma, cv2.CV_32F).var())
        return lap_var < self.min_lap_var, {"lap_var": lap_var}

    def treat(self, bgr: np.ndarray, check_first: bool = True) -> np.ndarray:
        """Apply edge-thresholded LAB-L* unsharp boost when softness is detected."""
        self._validate_bgr(bgr)
        if check_first and not self.detect(bgr)[0]:
            return bgr.copy()

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        luma = lab[:, :, 0].astype(np.float32)
        blurred = cv2.GaussianBlur(luma, (0, 0), self.sigma)
        detail = luma - blurred
        dz = max(self.deadzone, 1.0)
        weight = np.clip((np.abs(detail) - np.float32(self.deadzone)) / np.float32(dz), 0.0, 1.0)
        delta = np.clip(
            np.float32(self.amount) * detail * weight,
            np.float32(-self.max_delta),
            np.float32(self.max_delta),
        )
        lab[:, :, 0] = np.clip(np.round(luma + delta), 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
