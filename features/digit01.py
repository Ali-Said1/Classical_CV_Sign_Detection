"""Classical {0 vs 1} digit specialist features (HOG + Signed HOG + Multi-Scale LBP + Projections)."""
import cv2
import numpy as np

from .base import FeatureExtractor


def _build_riu2_lut() -> np.ndarray:
    """Map 8-bit LBP codes to 10 rotation-invariant uniform (riu2) bins."""
    lut = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        bits = [(code >> k) & 1 for k in range(8)]
        transitions = sum(bits[k] != bits[(k + 1) % 8] for k in range(8))
        if transitions <= 2:
            lut[code] = sum(bits)
    return lut


_RIU2_LUT = _build_riu2_lut()


def _lbp_offsets(radius: int):
    r = int(radius)
    return [
        (-r, -r), (-r, 0), (-r, r), (0, r),
        (r, r), (r, 0), (r, -r), (0, -r),
    ]


def _lbp_grid_hist(gray: np.ndarray, radius: int, grid: int = 4) -> np.ndarray:
    """Compute vectorized spatial-grid riu2 LBP histogram for a square grayscale patch."""
    pad = np.pad(gray, radius, mode="edge")
    h, w = gray.shape
    center = pad[radius:radius + h, radius:radius + w]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_lbp_offsets(radius)):
        nbr = pad[radius + dy:radius + dy + h, radius + dx:radius + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit)
    mapped = _RIU2_LUT[code]

    ch, cw = h // grid, w // grid
    parts = []
    for gy in range(grid):
        for gx in range(grid):
            cell = mapped[gy * ch:(gy + 1) * ch, gx * cw:(gx + 1) * cw]
            hist = np.bincount(cell.ravel(), minlength=10).astype(np.float32)
            parts.append(hist / (hist.sum() + 1e-9))
    return np.concatenate(parts)


class Digit01Extractor(FeatureExtractor):
    """
    Classical CV descriptor targeted at distinguishing Class 0 ('20') vs Class 1 ('30'):
      1. Left-digit fine unsigned HOG (32x32, cell=4x4, block=8x8, stride=4x4)   -> 1,764 dims
      2. Left-digit signed HOG (32x32, cell=8x8, block=16x16, stride=8x8)       ->   324 dims
      3. Inner-digit multi-scale riu2 LBP (40x40, 4x4 grid, R=1 & R=2)          ->   320 dims
      4. Left-digit dark-ink Otsu stroke projections (16 row + 16 col + 4x4)    ->    48 dims
    Total: 2,456 float32 features.
    """

    name = "digit01"
    COMPONENT_SLICES = {
        "hog_left_fine": slice(0, 1764),
        "hog_left_signed": slice(1764, 2088),
        "lbp": slice(2088, 2408),
        "proj": slice(2408, 2456),
    }

    @staticmethod
    def _crop_rel(img: np.ndarray, y0f: float, y1f: float, x0f: float, x1f: float, size: int) -> np.ndarray:
        h, w = img.shape[:2]
        y0 = max(0, min(h - 2, int(round(h * y0f))))
        y1 = max(y0 + 2, min(h, int(round(h * y1f))))
        x0 = max(0, min(w - 2, int(round(w * x0f))))
        x1 = max(x0 + 2, min(w, int(round(w * x1f))))
        patch = img[y0:y1, x0:x1]
        if patch.shape[:2] != (size, size):
            patch = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(patch)

    @staticmethod
    def _stroke_projections(gray_32: np.ndarray) -> np.ndarray:
        """Otsu dark-ink row/column/block projections for '2' vs '3' horizontal bars."""
        if float(gray_32.max() - gray_32.min()) < 4.0:
            return np.zeros(48, dtype=np.float32)
        _, inv_bin = cv2.threshold(
            gray_32, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        ink = (inv_bin > 0).astype(np.float32)
        row_p = ink.mean(axis=1).reshape(16, 2).mean(axis=1)
        col_p = ink.mean(axis=0).reshape(16, 2).mean(axis=1)
        blk_p = ink.reshape(4, 8, 4, 8).mean(axis=(1, 3)).ravel()
        return np.concatenate([row_p, col_p, blk_p]).astype(np.float32)

    def transform(self, images):
        images = list(images)
        if not images:
            return np.empty((0, 2456), dtype=np.float32)

        hog_fine = cv2.HOGDescriptor((32, 32), (8, 8), (4, 4), (4, 4), 9)
        hog_signed = cv2.HOGDescriptor(
            (32, 32), (16, 16), (8, 8), (8, 8), 9, 1, -1, 0, 0.2, False, 64, True
        )

        feats = np.empty((len(images), 2456), dtype=np.float32)
        for i, im in enumerate(images):
            # Left digit ('2' vs '3') ROI: y in [12:52], x in [8:40] on 64x64
            left_bgr = self._crop_rel(im, 0.1875, 0.8125, 0.125, 0.625, 32)
            # Inner two-digit ROI: y in [12:52], x in [10:54] on 64x64
            inner_gray = cv2.cvtColor(
                self._crop_rel(im, 0.1875, 0.8125, 0.15625, 0.84375, 40),
                cv2.COLOR_BGR2GRAY,
            )
            # Tighter left-digit stroke ROI: y in [14:50], x in [10:36] on 64x64
            ink_gray = cv2.cvtColor(
                self._crop_rel(im, 0.21875, 0.78125, 0.15625, 0.5625, 32),
                cv2.COLOR_BGR2GRAY,
            )

            f1 = hog_fine.compute(left_bgr).ravel()
            f2 = hog_signed.compute(left_bgr).ravel()
            f3 = np.concatenate(
                [_lbp_grid_hist(inner_gray, 1, grid=4), _lbp_grid_hist(inner_gray, 2, grid=4)]
            )
            f4 = self._stroke_projections(ink_gray)
            feats[i] = np.concatenate([f1, f2, f3, f4])

        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
