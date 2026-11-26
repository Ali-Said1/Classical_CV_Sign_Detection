"""SURF: dense multi-scale 64-D integral-image Haar-wavelet SURF + SPM BoVW + VLAD."""
import cv2
import numpy as np

from ._encoding import encode_spm_vlad, fit_spm_vlad_vocabs
from .base import FeatureExtractor


def _box_sum(ii, y0, y1, x0, x1):
    """Exact vectorized rectangle sum on a cv2.integral image (shape H+1, W+1)."""
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


class SURFExtractor(FeatureExtractor):
    """
    Classical Bay et al. (2006) 64-D upright SURF descriptor computed via integral
    Haar wavelets on a dense multi-scale grid, encoded via SPM BoVW + VLAD.
    """

    name = "surf"

    def __init__(
        self,
        scales=(2, 3),
        strides=(8, 12),
        n_words=64,
        n_vlad=8,
        seed=42,
    ):
        self.scales = tuple(int(s) for s in scales)
        self.strides = tuple(int(st) for st in strides)
        self.n_words = int(n_words)
        self.n_vlad = int(n_vlad)
        self.seed = int(seed)
        self.bow_vocab = None
        self.vlad_vocab = None

    def _dense_surf(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        des_parts = []
        coord_parts = []

        for s, stride in zip(self.scales, self.strides):
            sub = 2 * s          # size of each 4x4 subregion -> total patch = 8s x 8s
            half_patch = 2 * sub # 4s
            pad = half_patch + s + 1
            gp = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            hp, wp = gp.shape
            ii = cv2.integral(gp)

            # Haar-X (right s x 2s minus left s x 2s) and Haar-Y (bottom 2s x s minus top 2s x s)
            # centered at every pixel in [s : hp - s, s : wp - s]
            ys_m = np.arange(s, hp - s)
            xs_m = np.arange(s, wp - s)
            yy = ys_m[:, None]
            xx = xs_m[None, :]

            dx_valid = _box_sum(ii, yy - s, yy + s, xx, xx + s) - _box_sum(
                ii, yy - s, yy + s, xx - s, xx
            )
            dy_valid = _box_sum(ii, yy, yy + s, xx - s, xx + s) - _box_sum(
                ii, yy - s, yy, xx - s, xx + s
            )

            dx_map = np.zeros((hp, wp), dtype=np.float32)
            dy_map = np.zeros((hp, wp), dtype=np.float32)
            dx_map[s : hp - s, s : wp - s] = dx_valid.astype(np.float32)
            dy_map[s : hp - s, s : wp - s] = dy_valid.astype(np.float32)

            ii_dx = cv2.integral(dx_map)
            ii_dy = cv2.integral(dy_map)
            ii_adx = cv2.integral(np.abs(dx_map))
            ii_ady = cv2.integral(np.abs(dy_map))

            margin = max(stride // 2, 4)
            cy_vals = np.arange(margin, h - margin + 1, stride, dtype=np.int32)
            cx_vals = np.arange(margin, w - margin + 1, stride, dtype=np.int32)
            if len(cy_vals) == 0 or len(cx_vals) == 0:
                continue

            cy_grid, cx_grid = np.meshgrid(cy_vals, cx_vals, indexing="ij")
            cy_f = cy_grid.ravel()
            cx_f = cx_grid.ravel()
            pcy = cy_f + pad
            pcx = cx_f + pad

            n_pts = len(pcy)
            desc = np.empty((n_pts, 64), dtype=np.float32)
            col = 0
            for gy_i in range(-2, 2):
                y0 = pcy + gy_i * sub
                y1 = y0 + sub
                for gx_i in range(-2, 2):
                    x0 = pcx + gx_i * sub
                    x1 = x0 + sub
                    desc[:, col] = _box_sum(ii_dx, y0, y1, x0, x1)
                    desc[:, col + 1] = _box_sum(ii_dy, y0, y1, x0, x1)
                    desc[:, col + 2] = _box_sum(ii_adx, y0, y1, x0, x1)
                    desc[:, col + 3] = _box_sum(ii_ady, y0, y1, x0, x1)
                    col += 4

            norms = np.linalg.norm(desc, axis=1, keepdims=True)
            desc /= np.maximum(norms, np.float32(1e-9))
            des_parts.append(desc)
            coord_parts.append(
                np.column_stack(
                    [
                        cy_f.astype(np.float32) / max(float(h), 1.0),
                        cx_f.astype(np.float32) / max(float(w), 1.0),
                    ]
                )
            )

        if not des_parts:
            return None, None
        return np.vstack(des_parts), np.vstack(coord_parts)

    def fit(self, images, y=None):
        des_list = [self._dense_surf(im)[0] for im in images]
        self.bow_vocab, self.vlad_vocab = fit_spm_vlad_vocabs(
            des_list, n_words=self.n_words, n_vlad=self.n_vlad, seed=self.seed
        )
        return self

    def transform(self, images):
        if self.bow_vocab is None or self.vlad_vocab is None:
            raise RuntimeError("SURFExtractor must be fit() before transform().")
        images = list(images)
        out_dim = 5 * self.n_words + self.n_vlad * 64
        out = np.zeros((len(images), out_dim), dtype=np.float32)
        for i, img in enumerate(images):
            des, coords = self._dense_surf(img)
            out[i] = encode_spm_vlad(
                des,
                coords,
                self.bow_vocab,
                self.vlad_vocab,
                self.n_words,
                self.n_vlad,
                64,
            )
        return out
