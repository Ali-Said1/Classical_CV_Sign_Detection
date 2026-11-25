"""
contrast.py
===========
Gated, hue-preserving Classical CV exposure (LAB-L adaptive gamma) and contrast
(Capped Global CLHE) modules packaged as pickle-safe classes with detect() and treat().
"""

from typing import Any, Dict, Tuple

import cv2
import numpy as np


class LuminanceGammaCorrector:
    """
    Hue-preserving LAB-L adaptive inverse-gamma corrector for dark/underexposed signs.

    Operates strictly on normalized CIE LAB L* in [0, 1] so hues never shift, and
    bypasses well-exposed or bright-sky images untouched via detect().
    """

    def __init__(
        self,
        dark_med_ratio: float = 0.18,
        max_p95_ratio: float = 0.58,
        target_med_ratio: float = 0.32,
        gamma_bounds: Tuple[float, float] = (0.55, 1.0),
    ) -> None:
        self.dark_med_ratio = float(dark_med_ratio)
        self.max_p95_ratio = float(max_p95_ratio)
        self.target_med_ratio = float(target_med_ratio)
        self.gamma_bounds = (float(gamma_bounds[0]), float(gamma_bounds[1]))

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}.")

    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Check whether the image is genuinely dark/underexposed in CIE LAB lightness."""
        self._validate_bgr(bgr)
        lab = cv2.cvtColor((bgr.astype(np.float32) / np.float32(255.0)), cv2.COLOR_BGR2LAB)
        L = np.clip(lab[:, :, 0] / np.float32(100.0), 0.0, 1.0)
        med = float(np.median(L))
        p95 = float(np.percentile(L, 95))
        needs = (med < self.dark_med_ratio) and (p95 < self.max_p95_ratio)
        return needs, {"med_L": med, "p95_L": p95}

    def treat(self, bgr: np.ndarray, check_first: bool = True) -> np.ndarray:
        """Lift dark luminance toward target_med_ratio using analytical inverse gamma on LAB-L."""
        self._validate_bgr(bgr)
        needs, info = self.detect(bgr)
        if check_first and not needs:
            return bgr.copy()

        lab = cv2.cvtColor((bgr.astype(np.float32) / np.float32(255.0)), cv2.COLOR_BGR2LAB)
        L = np.clip(lab[:, :, 0] / np.float32(100.0), 0.0, 1.0)
        med = max(float(info["med_L"]), 0.03)
        g_lo, g_hi = self.gamma_bounds
        g = float(np.clip(np.log(self.target_med_ratio) / np.log(med), g_lo, g_hi))
        lab[:, :, 0] = (L ** np.float32(g)) * np.float32(100.0)
        return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255.0, 0, 255).astype(np.uint8)


class ContrastEnhancer:
    """
    Gated Capped Global CLHE on CIE LAB lightness.

    Uses tileGridSize=(1, 1) (strictly monotonic and scale-invariant across small and
    large crops) with a capped delta blend so dark corners never blow up into white blotches.
    """

    def __init__(
        self,
        min_dynamic_range: float = 0.30,
        clip_limit: float = 2.0,
        tile_grid: Tuple[int, int] = (1, 1),
        max_delta: float = 20.0,
        blend: float = 0.65,
    ) -> None:
        self.min_dynamic_range = float(min_dynamic_range)
        self.clip_limit = float(clip_limit)
        self.tile_grid = (int(tile_grid[0]), int(tile_grid[1]))
        self.max_delta = float(max_delta)
        self.blend = float(blend)

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}.")

    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Check whether the image uses less than min_dynamic_range of [0, 1] lightness."""
        self._validate_bgr(bgr)
        L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        p5, p95 = np.percentile(L, [5, 95])
        dr = float(p95 - p5) / 255.0
        return dr < self.min_dynamic_range, {"dynamic_range": dr, "p5": float(p5), "p95": float(p95)}

    def treat(self, bgr: np.ndarray, check_first: bool = True) -> np.ndarray:
        """Apply Capped Global CLHE strictly to LAB lightness when low contrast is detected."""
        self._validate_bgr(bgr)
        if check_first and not self.detect(bgr)[0]:
            return bgr.copy()

        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        L_cl = (
            cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid)
            .apply(lab[:, :, 0])
            .astype(np.float32)
        )
        delta = np.clip(L_cl - L, np.float32(-self.max_delta), np.float32(self.max_delta))
        lab[:, :, 0] = np.clip(L + np.float32(self.blend) * delta, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
