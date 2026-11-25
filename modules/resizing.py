"""
resizing.py
===========
Aspect-ratio-preserving letterbox resizer packaged as a pickle-safe class
with separate detect() and treat() methods.
"""

from typing import Any, Dict, Tuple, Union

import cv2
import numpy as np


class LetterboxResizer:
    """Uniformly scale BGR images to target_size x target_size with letterboxing."""

    def __init__(
        self,
        target_size: int = 64,
        border_mode: int = cv2.BORDER_REPLICATE,
        border_value: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        self.target_size = int(target_size)
        self.border_mode = int(border_mode)
        self.border_value = (
            int(border_value[0]),
            int(border_value[1]),
            int(border_value[2]),
        )

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}.")

    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Check whether the image dimensions differ from target_size x target_size."""
        self._validate_bgr(bgr)
        h, w = bgr.shape[:2]
        needs = (h != self.target_size) or (w != self.target_size)
        return needs, {
            "orig_shape": (h, w),
            "target_size": self.target_size,
            "aspect_ratio": float(w) / max(float(h), 1.0),
        }

    def treat(
        self,
        bgr: np.ndarray,
        check_first: bool = True,
        return_box: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Scale uniformly to fit target_size x target_size and pad borders so aspect ratio
        is preserved. When return_box=True, also returns the valid content box
        (y0, y1, x0, x1) so downstream HOG features can account for padded regions.
        """
        self._validate_bgr(bgr)
        h, w = bgr.shape[:2]
        s = self.target_size

        if check_first and not self.detect(bgr)[0]:
            out = bgr.copy()
            return (out, (0, h, 0, w)) if return_box else out

        scale = float(s) / float(max(h, w))
        new_w = max(int(round(w * scale)), 1)
        new_h = max(int(round(h * scale)), 1)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

        pad_x = (s - new_w) // 2
        pad_y = (s - new_h) // 2
        pad_right = s - new_w - pad_x
        pad_bottom = s - new_h - pad_y

        out = cv2.copyMakeBorder(
            resized,
            pad_y,
            pad_bottom,
            pad_x,
            pad_right,
            self.border_mode,
            value=self.border_value,
        )
        if return_box:
            return out, (pad_y, pad_y + new_h, pad_x, pad_x + new_w)
        return out
