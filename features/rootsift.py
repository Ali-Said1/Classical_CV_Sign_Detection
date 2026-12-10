"""RootSIFT Bag-of-Visual-Words extractor (128 words, L1 -> sqrt normalization)."""
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .base import FeatureExtractor


class RootSIFTExtractor(FeatureExtractor):
    """RootSIFT BoVW (contrastThreshold=0.02, edgeThreshold=12, L1->sqrt, K=128)."""

    name = "rootsift128"

    def __init__(
        self,
        n_words: int = 128,
        contrast_threshold: float = 0.02,
        edge_threshold: int = 12,
        seed: int = 42,
    ):
        self.n_words = int(n_words)
        self.contrast_threshold = float(contrast_threshold)
        self.edge_threshold = int(edge_threshold)
        self.seed = int(seed)
        self.vocab = None

    def _create_sift(self):
        return cv2.SIFT_create(
            contrastThreshold=self.contrast_threshold,
            edgeThreshold=self.edge_threshold,
        )

    @staticmethod
    def _describe(sift, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, des = sift.detectAndCompute(gray, None)
        if des is None or len(des) == 0:
            return None
        d = des.astype(np.float32)
        d /= d.sum(axis=1, keepdims=True) + np.float32(1e-9)
        return np.sqrt(np.maximum(d, np.float32(0.0)))

    def fit(self, images, y=None, max_fit_imgs: int = 10000, max_des: int = 200000):
        images = list(images)
        rng = np.random.default_rng(self.seed)
        if len(images) > max_fit_imgs:
            idx = rng.choice(len(images), size=max_fit_imgs, replace=False)
            sub = [images[j] for j in idx]
        else:
            sub = images
        sift = self._create_sift()
        des = [d for d in (self._describe(sift, im) for im in sub) if d is not None]
        if not des:
            raise RuntimeError("RootSIFT found no descriptors in training images.")
        all_des = np.vstack(des).astype(np.float32)
        if len(all_des) > max_des:
            all_des = all_des[rng.choice(len(all_des), size=max_des, replace=False)]
        self.vocab = MiniBatchKMeans(
            n_clusters=self.n_words, random_state=self.seed, n_init=3, batch_size=4096
        ).fit(all_des)
        return self

    def transform(self, images):
        if self.vocab is None:
            raise RuntimeError("RootSIFTExtractor must be fit() before transform().")
        images = list(images)
        if not images:
            return np.empty((0, self.n_words), dtype=np.float32)
        sift = self._create_sift()
        centers = self.vocab.cluster_centers_.astype(np.float32)
        c_sq = (centers * centers).sum(axis=1)[None, :]
        c_t = centers.T
        out = np.zeros((len(images), self.n_words), dtype=np.float32)
        for i, im in enumerate(images):
            d = self._describe(sift, im)
            if d is None:
                continue
            dist = c_sq - 2.0 * (d @ c_t)
            words = np.argmin(dist, axis=1)
            hist = np.bincount(words, minlength=self.n_words).astype(np.float32)
            out[i] = hist / (hist.sum() + np.float32(1e-9))
        return out
