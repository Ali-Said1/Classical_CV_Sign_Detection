"""RIFT: Rotation-Invariant Feature Transform (Lazebnik et al. 2005) + SPM BoVW + VLAD."""
import cv2
import numpy as np

from ._encoding import encode_spm_vlad, fit_spm_vlad_vocabs
from .base import FeatureExtractor


class RIFTExtractor(FeatureExtractor):
    """
    Classical Rotation-Invariant Feature Transform (annular rings with radial-
    relative gradient orientation histograms) aggregated via SPM BoVW + VLAD.
    """

    name = "rift"

    def __init__(
        self,
        radius=10,
        n_rings=4,
        n_bins=8,
        stride=8,
        n_words=64,
        n_vlad=8,
        seed=42,
    ):
        self.radius = int(radius)
        self.n_rings = int(n_rings)
        self.n_bins = int(n_bins)
        self.stride = int(stride)
        self.n_words = int(n_words)
        self.n_vlad = int(n_vlad)
        self.seed = int(seed)
        self.bow_vocab = None
        self.vlad_vocab = None
        self._init_ring_lut()

    def _init_ring_lut(self):
        r_max = self.radius
        offs = np.arange(-r_max, r_max + 1, dtype=np.int32)
        dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
        dist = np.hypot(dx_g.astype(np.float32), dy_g.astype(np.float32))
        mask = (dist > 0.0) & (dist <= float(r_max))
        self._dy = dy_g[mask]
        self._dx = dx_g[mask]
        self._ring_idx = np.minimum(
            (dist[mask] / float(r_max) * float(self.n_rings)).astype(np.int32),
            self.n_rings - 1,
        )
        self._rad_ang = np.arctan2(
            self._dy.astype(np.float32), self._dx.astype(np.float32)
        )

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._init_ring_lut()

    def _describe_centers(self, gray, cy_arr, cx_arr):
        """Compute rotation-invariant 32-D RIFT descriptors at explicit pixel centers."""
        pad = self.radius + 1
        gp = cv2.copyMakeBorder(
            gray.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE
        )
        gx = cv2.Sobel(gp, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gp, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        grad_ang = np.arctan2(gy, gx)

        py = cy_arr[:, None] + pad + self._dy[None, :]
        px = cx_arr[:, None] + pad + self._dx[None, :]
        p_mag = mag[py, px]
        rel = (grad_ang[py, px] - self._rad_ang[None, :]) % np.float32(2.0 * np.pi)

        bin_pos = rel * np.float32(self.n_bins / (2.0 * np.pi))
        b0 = np.floor(bin_pos).astype(np.int32) % self.n_bins
        b1 = (b0 + 1) % self.n_bins
        w1 = bin_pos - np.floor(bin_pos)
        w0 = np.float32(1.0) - w1

        n_pts = len(cy_arr)
        dim = self.n_rings * self.n_bins
        flat_hist = np.zeros((n_pts, dim), dtype=np.float32)
        ring_base = self._ring_idx[None, :] * self.n_bins
        row_idx = np.arange(n_pts, dtype=np.int32)[:, None]

        np.add.at(flat_hist, (row_idx, ring_base + b0), p_mag * w0)
        np.add.at(flat_hist, (row_idx, ring_base + b1), p_mag * w1)

        # Root-RIFT normalization (L1 -> sqrt)
        flat_hist /= flat_hist.sum(axis=1, keepdims=True) + np.float32(1e-9)
        flat_hist = np.sqrt(np.maximum(flat_hist, np.float32(0.0)))
        return flat_hist

    def _dense_rift(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        margin = max(self.stride // 2, 4)
        cy_vals = np.arange(margin, h - margin + 1, self.stride, dtype=np.int32)
        cx_vals = np.arange(margin, w - margin + 1, self.stride, dtype=np.int32)
        if len(cy_vals) == 0 or len(cx_vals) == 0:
            return None, None
        cy_g, cx_g = np.meshgrid(cy_vals, cx_vals, indexing="ij")
        cy_f, cx_f = cy_g.ravel(), cx_g.ravel()
        des = self._describe_centers(gray, cy_f, cx_f)
        coords = np.column_stack(
            [
                cy_f.astype(np.float32) / max(float(h), 1.0),
                cx_f.astype(np.float32) / max(float(w), 1.0),
            ]
        )
        return des, coords

    def fit(self, images, y=None):
        des_list = [self._dense_rift(im)[0] for im in images]
        self.bow_vocab, self.vlad_vocab = fit_spm_vlad_vocabs(
            des_list, n_words=self.n_words, n_vlad=self.n_vlad, seed=self.seed
        )
        return self

    def transform(self, images):
        if self.bow_vocab is None or self.vlad_vocab is None:
            raise RuntimeError("RIFTExtractor must be fit() before transform().")
        images = list(images)
        dim = self.n_rings * self.n_bins
        out_dim = 5 * self.n_words + self.n_vlad * dim
        out = np.zeros((len(images), out_dim), dtype=np.float32)
        for i, img in enumerate(images):
            des, coords = self._dense_rift(img)
            out[i] = encode_spm_vlad(
                des,
                coords,
                self.bow_vocab,
                self.vlad_vocab,
                self.n_words,
                self.n_vlad,
                dim,
            )
        return out
