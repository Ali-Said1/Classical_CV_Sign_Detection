"""HSV colour-histogram features."""
import cv2
import numpy as np

from .base import FeatureExtractor

HSV_BINS = (16, 8, 8)         # H, S, V histogram bins
_RANGES = ((0, 180), (0, 256), (0, 256))


class HSVExtractor(FeatureExtractor):
    name = "hsv"

    def __init__(self, bins=HSV_BINS):
        self.bins = tuple(bins)

    def transform(self, images):
        out = []
        for img in images:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            parts = []
            for ch, (bins, rng) in enumerate(zip(self.bins, _RANGES)):
                hist = cv2.calcHist([hsv], [ch], None, [bins], list(rng)).ravel()
                parts.append(hist / (hist.sum() + 1e-9))
            out.append(np.concatenate(parts))
        return np.stack(out).astype(np.float32)