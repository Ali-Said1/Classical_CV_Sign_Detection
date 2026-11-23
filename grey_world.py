"""
grey_world.py
=============
Gated low-chroma RGB white balancer packaged as a pickle-safe class with
separate detect() and treat() methods (no spatial border assumptions).
"""

from typing import Any, Dict, Tuple

import numpy as np


class WhiteBalancer:
    """
    Gated multiplicative RGB white balancer.

    Estimates illuminant cast strictly from mid-luminance, lowest-relative-chroma
    (near-neutral) pixels rather than assuming an arbitrary border strip is gray.
    Triggers only when a genuine global RGB imbalance is detected.
    """

    def __init__(
        self,
        neutral_pct: float = 30.0,
        min_luma: float = 25.0,
        max_luma: float = 240.0,
        cast_ratio_thr: float = 1.12,
        strength: float = 0.75,
        gain_bounds: Tuple[float, float] = (0.75, 1.35),
    ) -> None:
        self.neutral_pct = float(neutral_pct)
        self.min_luma = float(min_luma)
        self.max_luma = float(max_luma)
        self.cast_ratio_thr = float(cast_ratio_thr)
        self.strength = float(strength)
        self.gain_bounds = (float(gain_bounds[0]), float(gain_bounds[1]))

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}.")

    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Detect whether near-neutral pixels exhibit a global RGB color cast."""
        self._validate_bgr(bgr)
        img = bgr.astype(np.float32)
        luma = img.mean(axis=2)
        valid = (luma >= self.min_luma) & (luma <= self.max_luma)
        if int(valid.sum()) < 16:
            return False, {"ratio": 1.0, "gains": (1.0, 1.0, 1.0)}

        mx = img.max(axis=2)
        mn = img.min(axis=2)
        rel_c = (mx - mn) / np.maximum(mx, np.float32(1.0))
        thr = float(np.percentile(rel_c[valid], self.neutral_pct))
        neut = valid & (rel_c <= max(thr, 1e-4))
        if int(neut.sum()) < 10:
            return False, {"ratio": 1.0, "gains": (1.0, 1.0, 1.0)}

        med_bgr = np.median(img[neut], axis=0)
        lo, hi = float(med_bgr.min()), float(med_bgr.max())
        if lo < 5.0:
            return False, {"ratio": 1.0, "gains": (1.0, 1.0, 1.0)}

        ratio = hi / lo
        gray_ref = float(med_bgr.mean())
        raw_gains = gray_ref / np.maximum(med_bgr, np.float32(1.0))
        g_lo, g_hi = self.gain_bounds
        gains = np.clip(1.0 + self.strength * (raw_gains - 1.0), g_lo, g_hi)
        needs = ratio > self.cast_ratio_thr
        return needs, {"ratio": ratio, "gains": tuple(float(g) for g in gains)}

    def treat(self, bgr: np.ndarray, check_first: bool = True) -> np.ndarray:
        """Apply bounded multiplicative RGB gains when a global color cast is detected."""
        self._validate_bgr(bgr)
        needs, info = self.detect(bgr)
        if check_first and not needs:
            return bgr.copy()

        gains = np.array(info["gains"], dtype=np.float32).reshape(1, 1, 3)
        return np.clip(bgr.astype(np.float32) * gains, 0.0, 255.0).astype(np.uint8)
