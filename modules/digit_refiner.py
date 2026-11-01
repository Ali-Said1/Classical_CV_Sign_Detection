# digit_refiner.py
# Second stage: decides class 0 vs class 1 (e.g. 20 vs 30 km/h) from a high-resolution
# crop of the sign's digit area. Only used when stage 1 predicts 0 or 1.
# The crop is found adaptively (Hough circle -> crop relative to radius), with a
# fixed-box fallback when no plausible circle is detected.
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import cv2
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from glare_pipeline import GlareRemover


class DigitRefiner:
    def __init__(
        self,
        preprocessor: Optional[GlareRemover] = None,   # should be a GlareRemover with size=(96, 96)
        crop: Tuple[float, float, float, float] = (0.20, 0.80, 0.28, 0.72),  # fallback box: x0, x1, y0, y1 (fractions)
        out_size: Tuple[int, int] = (64, 48),          # (width, height) the crop is resized to
        hog_cell: Tuple[int, int] = (4, 4),
        C: float = 1.0,
        adaptive: bool = True,                          # find the sign circle and crop relative to it
        radius_box: Tuple[float, float] = (0.55, 0.40),  # crop half-width / half-height as multiples of radius
    ):
        self.preprocessor = preprocessor if preprocessor is not None else GlareRemover(size=(96, 96))
        self.crop = crop
        self.out_size = out_size
        self.hog_cell = hog_cell
        self.C = C
        self.adaptive = adaptive
        self.radius_box = radius_box
        self.scaler: Optional[StandardScaler] = None
        self.clf: Optional[LogisticRegression] = None
        self.n_circle = 0       # frames where a circle was found
        self.n_fallback = 0     # frames that used the fixed box

    def __setstate__(self, state):
        """Lets models pickled before the adaptive crop existed still load (they keep the fixed box)."""
        self.__dict__.update(state)
        self.__dict__.setdefault("adaptive", False)
        self.__dict__.setdefault("radius_box", (0.55, 0.40))
        self.__dict__.setdefault("n_circle", 0)
        self.__dict__.setdefault("n_fallback", 0)

    # ---------- cropping ----------
    def _find_circle(self, g: np.ndarray):
        """Strongest circle via gradient-based Hough, or None if missing / implausible."""
        h, w = g.shape[:2]
        blur = cv2.GaussianBlur(g, (5, 5), 0)
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1, minDist=h,
            param1=100, param2=18,
            minRadius=int(0.30 * h), maxRadius=int(0.52 * h),
        )
        if circles is None:
            return None
        cx, cy, r = (float(v) for v in circles[0][0])
        # sanity: the sign should be roughly centred in the frame
        if abs(cx - w / 2) > 0.2 * w or abs(cy - h / 2) > 0.2 * h:
            return None
        return cx, cy, r

    def _fixed_box(self, w: int, h: int):
        fx0, fx1, fy0, fy1 = self.crop
        return fx0 * w, fx1 * w, fy0 * h, fy1 * h

    def crop_image(self, img: Union[str, Path, np.ndarray], is_bgr: bool = True) -> np.ndarray:
        """Glare-removed image -> digit crop (circle-relative if found, else fixed box)."""
        g = self.preprocessor.transform(img, is_bgr=is_bgr)
        h, w = g.shape[:2]

        circ = self._find_circle(g) if self.adaptive else None
        box = None
        if circ is not None:
            cx, cy, r = circ
            rx, ry = self.radius_box
            box = (cx - rx * r, cx + rx * r, cy - ry * r, cy + ry * r)

        def clamp(b):
            x0, x1, y0, y1 = b
            return (max(0, int(round(x0))), min(w, int(round(x1))),
                    max(0, int(round(y0))), min(h, int(round(y1))))

        if box is not None:
            x0, x1, y0, y1 = clamp(box)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                self.n_circle += 1
            else:
                box = None
        if box is None:
            self.n_fallback += 1
            x0, x1, y0, y1 = clamp(self._fixed_box(w, h))

        c = g[y0:y1, x0:x1]
        return cv2.resize(c, self.out_size, interpolation=cv2.INTER_CUBIC)

    # ---------- features ----------
    def features(self, img: Union[str, Path, np.ndarray], is_bgr: bool = True) -> np.ndarray:
        c = self.crop_image(img, is_bgr=is_bgr)
        return hog(
            c, orientations=9, pixels_per_cell=self.hog_cell,
            cells_per_block=(2, 2), block_norm="L2-Hys",
        ).astype(np.float32)

    # ---------- training / inference on precomputed features ----------
    def fit_from_features(self, X: np.ndarray, y: np.ndarray) -> "DigitRefiner":
        self.scaler = StandardScaler().fit(X)
        # class_weight="balanced" handles the 0-vs-1 imbalance without augmentation
        self.clf = LogisticRegression(
            C=self.C, class_weight="balanced", max_iter=2000
        ).fit(self.scaler.transform(X), y)
        return self

    def predict_from_features(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(X))

    # ---------- convenience wrappers on paths / images ----------
    def fit(self, paths: List[Path], labels: List[int]) -> "DigitRefiner":
        self.n_circle = self.n_fallback = 0
        keep = [(p, c) for p, c in zip(paths, labels) if c in (0, 1)]
        X = np.array([self.features(p) for p, _ in keep], dtype=np.float32)
        y = np.array([c for _, c in keep])
        print(f"[DigitRefiner] training on {len(y)} frames "
              f"(class 0: {(y == 0).sum()}, class 1: {(y == 1).sum()}), feature dim {X.shape[1]}")
        print(f"[DigitRefiner] train crops: circle {self.n_circle}, fixed-box fallback {self.n_fallback}")
        return self.fit_from_features(X, y)

    def predict_paths(self, paths: List[Path]) -> np.ndarray:
        X = np.array([self.features(p) for p in paths], dtype=np.float32)
        return self.predict_from_features(X)

    def predict_proba(self, img: Union[str, Path, np.ndarray], is_bgr: bool = True) -> np.ndarray:
        """Returns [P(class 0), P(class 1)] for one image."""
        f = self.features(img, is_bgr=is_bgr)[None, :]
        return self.clf.predict_proba(self.scaler.transform(f))[0]