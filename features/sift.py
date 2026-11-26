"""SIFT: a bag-of-visual-words extractor for classification."""
import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from .base import FeatureExtractor

# ========= SIFT =========
SIFT_N_FEATURES = 0                                 # 0 = keep all
SIFT_CONTRAST_THRESHOLD = 0.04
SIFT_EDGE_THRESHOLD = 10
SIFT_SIGMA = 1.6

# ========= Bag of visual words =========
BOVW_N_WORDS = 64
BOVW_SEED = 42


def _create_sift():
    return cv2.SIFT_create(
        nfeatures=SIFT_N_FEATURES,
        contrastThreshold=SIFT_CONTRAST_THRESHOLD,
        edgeThreshold=SIFT_EDGE_THRESHOLD,
        sigma=SIFT_SIGMA,
    )


class SIFTExtractor(FeatureExtractor):
    """SIFT descriptors -> k-means vocabulary -> normalised word histogram."""

    name = "sift"

    def __init__(self, n_words=BOVW_N_WORDS, seed=BOVW_SEED):
        self.n_words = int(n_words)
        self.seed = int(seed)
        self.vocab = None

    @staticmethod
    def _describe(sift, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return sift.detectAndCompute(gray, None)[1]   # None if no keypoints

    def fit(self, images, y=None):
        sift = _create_sift()
        des = [d for d in (self._describe(sift, im) for im in images) if d is not None]
        if not des:
            raise RuntimeError("SIFT found no descriptors in the training images.")
        self.vocab = MiniBatchKMeans(
            n_clusters=self.n_words, random_state=self.seed, n_init=3
        ).fit(np.vstack(des).astype(np.float32))
        return self

    def transform(self, images):
        if self.vocab is None:
            raise RuntimeError("SIFTExtractor must be fit() before transform().")
        sift = _create_sift()
        images = list(images)
        out = np.zeros((len(images), self.n_words), np.float32)
        for i, img in enumerate(images):
            des = self._describe(sift, img)
            if des is None:
                continue                              # all-zero histogram
            words = self.vocab.predict(des.astype(np.float32))
            hist = np.bincount(words, minlength=self.n_words).astype(np.float32)
            out[i] = hist / (hist.sum() + 1e-9)
        return out