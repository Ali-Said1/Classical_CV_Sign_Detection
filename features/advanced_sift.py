"""Advanced SIFT: dense multi-scale RootSIFT + 2x2 Spatial Pyramid BoVW + VLAD."""
import cv2
import numpy as np

from ._encoding import encode_spm_vlad, fit_spm_vlad_vocabs
from .base import FeatureExtractor


class AdvancedSIFTExtractor(FeatureExtractor):
    """
    Dense multi-scale RootSIFT aggregated via Spatial Pyramid BoVW (1x1 + 2x2)
    and signed-power-normalized VLAD.
    """

    name = "adv_sift"

    def __init__(
        self,
        strides=(8, 16),
        kp_sizes=(12.0, 24.0),
        n_words=64,
        n_vlad=8,
        seed=42,
    ):
        self.strides = tuple(int(s) for s in strides)
        self.kp_sizes = tuple(float(k) for k in kp_sizes)
        self.n_words = int(n_words)
        self.n_vlad = int(n_vlad)
        self.seed = int(seed)
        self.bow_vocab = None
        self.vlad_vocab = None

    def _dense_rootsift(self, sift, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        kps = []
        coords = []
        for stride, sz in zip(self.strides, self.kp_sizes):
            margin = max(stride // 2, 4)
            ys = range(margin, max(margin + 1, h - margin + 1), stride)
            xs = range(margin, max(margin + 1, w - margin + 1), stride)
            for y in ys:
                yn = float(y) / max(float(h), 1.0)
                for x in xs:
                    kps.append(cv2.KeyPoint(float(x), float(y), sz))
                    coords.append((yn, float(x) / max(float(w), 1.0)))
        if not kps:
            return None, None
        _, des = sift.compute(gray, kps)
        if des is None or len(des) == 0:
            return None, None
        des = des.astype(np.float32)
        des /= des.sum(axis=1, keepdims=True) + np.float32(1e-9)
        des = np.sqrt(np.maximum(des, np.float32(0.0)))
        return des, np.asarray(coords, dtype=np.float32)

    def fit(self, images, y=None):
        sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=15)
        des_list = [self._dense_rootsift(sift, im)[0] for im in images]
        self.bow_vocab, self.vlad_vocab = fit_spm_vlad_vocabs(
            des_list, n_words=self.n_words, n_vlad=self.n_vlad, seed=self.seed
        )
        return self

    def transform(self, images):
        if self.bow_vocab is None or self.vlad_vocab is None:
            raise RuntimeError("AdvancedSIFTExtractor must be fit() before transform().")
        sift = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=15)
        images = list(images)
        out_dim = 5 * self.n_words + self.n_vlad * 128
        out = np.zeros((len(images), out_dim), dtype=np.float32)
        for i, img in enumerate(images):
            des, coords = self._dense_rootsift(sift, img)
            out[i] = encode_spm_vlad(
                des,
                coords,
                self.bow_vocab,
                self.vlad_vocab,
                self.n_words,
                self.n_vlad,
                128,
            )
        return out
