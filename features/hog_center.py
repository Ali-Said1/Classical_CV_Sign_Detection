"""Central digit-zone HOG features (HOGCenterExtractor)."""
import cv2
import numpy as np

from .base import FeatureExtractor


class HOGCenterExtractor(FeatureExtractor):
    """
    BGR Histogram of Oriented Gradients computed on the deterministic central
    digit region (15%-85% crop resized to 48x48; zero Hough jitter).
    """

    name = "hog_center"

    def __init__(
        self,
        crop_frac=(0.15625, 0.84375),
        patch_size=48,
        cell_size=(6, 6),
        block_size=(12, 12),
        block_stride=(6, 6),
        nbins=9,
    ):
        self.crop_frac = (float(crop_frac[0]), float(crop_frac[1]))
        self.patch_size = int(patch_size)
        self.cell_size = tuple(int(v) for v in cell_size)
        self.block_size = tuple(int(v) for v in block_size)
        self.block_stride = tuple(int(v) for v in block_stride)
        self.nbins = int(nbins)

    def _center_crop(self, img):
        h, w = img.shape[:2]
        y0 = max(0, min(h - 2, int(round(h * self.crop_frac[0]))))
        y1 = max(y0 + 2, min(h, int(round(h * self.crop_frac[1]))))
        x0 = max(0, min(w - 2, int(round(w * self.crop_frac[0]))))
        x1 = max(x0 + 2, min(w, int(round(w * self.crop_frac[1]))))
        crop = img[y0:y1, x0:x1]
        if crop.shape[:2] != (self.patch_size, self.patch_size):
            crop = cv2.resize(
                crop, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR
            )
        return np.ascontiguousarray(crop)

    def transform(self, images):
        images = list(images)
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        s = self.patch_size
        hog = cv2.HOGDescriptor(
            (s, s), self.block_size, self.block_stride, self.cell_size, self.nbins
        )
        feats = [hog.compute(self._center_crop(im)).ravel() for im in images]
        return np.stack(feats).astype(np.float32)
