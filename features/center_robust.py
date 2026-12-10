"""Glare/rain-resilient central-zone multi-view descriptor (riu2 LBP + signed HOG + chromatic HOG)."""
import cv2
import numpy as np

from .base import FeatureExtractor
from .digit01 import _RIU2_LUT, _lbp_offsets


def _lbp_grid_hist(gray: np.ndarray, radius: int, grid: int = 4) -> np.ndarray:
    """Vectorized spatial-grid riu2 LBP histogram for a square grayscale patch."""
    pad = np.pad(gray, radius, mode="edge")
    h, w = gray.shape
    center = pad[radius:radius + h, radius:radius + w]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_lbp_offsets(radius)):
        nbr = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit)
    mapped = _RIU2_LUT[code]

    ch, cw = h // grid, w // grid
    cells = (
        mapped[: grid * ch, : grid * cw]
        .reshape(grid, ch, grid, cw)
        .transpose(0, 2, 1, 3)
        .reshape(grid * grid, ch * cw)
    )
    parts = np.empty((grid * grid, 10), dtype=np.float32)
    inv_n = np.float32(1.0 / (ch * cw + 1e-9))
    for c_i in range(grid * grid):
        parts[c_i] = np.bincount(cells[c_i], minlength=10).astype(np.float32) * inv_n
    return parts.ravel()


class CenterRobustExtractor(FeatureExtractor):
    """
    Central-zone multi-view descriptor (968 float32 dims):
      - lbp_c48   [0:320]   : 48x48 center crop (15.6%-84.4%) riu2 LBP (4x4 grid, R=1 & R=2)
      - hog_s48   [320:644] : 48x48 center crop signed HOG (cell=12, block=24, stride=12, 9 bins)
      - hog_chr48 [644:968] : 48x48 center crop chromatic [a*, b*, R-B] HOG
    """

    name = "center_robust"
    COMPONENT_SLICES = {
        "lbp_c48": slice(0, 320),
        "hog_s48": slice(320, 644),
        "hog_chr48": slice(644, 968),
    }

    def transform(self, images):
        images = list(images)
        if not images:
            return np.empty((0, 968), dtype=np.float32)
        hog_s48 = cv2.HOGDescriptor(
            (48, 48), (24, 24), (12, 12), (12, 12), 9, 1, -1, 0, 0.2, False, 64, True
        )
        hog_u48 = cv2.HOGDescriptor((48, 48), (24, 24), (12, 12), (12, 12), 9)
        out = np.empty((len(images), 968), dtype=np.float32)
        for i, im in enumerate(images):
            if im.shape[:2] != (64, 64):
                im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            g48 = cv2.resize(gray[10:54, 10:54], (48, 48), interpolation=cv2.INTER_LINEAR)

            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
            rb_u8 = np.clip(
                (im[:, :, 2].astype(np.int16) - im[:, :, 0].astype(np.int16)) // 2 + 128,
                0,
                255,
            ).astype(np.uint8)
            chroma = np.stack([lab[:, :, 1], lab[:, :, 2], rb_u8], axis=2)
            c48 = cv2.resize(chroma[10:54, 10:54], (48, 48), interpolation=cv2.INTER_LINEAR)

            out[i, 0:160] = _lbp_grid_hist(g48, 1, grid=4)
            out[i, 160:320] = _lbp_grid_hist(g48, 2, grid=4)
            out[i, 320:644] = hog_s48.compute(g48).ravel()
            out[i, 644:968] = hog_u48.compute(c48).ravel()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
