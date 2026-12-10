"""Glare/rain-resilient left-digit {0 vs 1} Wave-2 descriptor (CLAHE HOG + Gabor + diagonal projections)."""
import cv2
import numpy as np

from .base import FeatureExtractor


def _build_gabor_bank():
    bank = []
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        for lambd in (4.0, 7.0):
            k = cv2.getGaborKernel(
                (9, 9), sigma=2.2, theta=theta, lambd=lambd, gamma=0.6, psi=0.0, ktype=cv2.CV_32F
            )
            k -= k.mean()
            k /= np.linalg.norm(k) + 1e-6
            bank.append(k)
    return bank


_GABORS = _build_gabor_bank()
_Y32, _X32 = np.mgrid[0:32, 0:32]
_ANTI_BIN = np.minimum(((_Y32 + _X32) * 16) // 63, 15).ravel()
_MAIN_BIN = np.minimum(((_Y32 - _X32 + 31) * 16) // 63, 15).ravel()
_ANTI_CNT = np.bincount(_ANTI_BIN, minlength=16).astype(np.float32)
_MAIN_CNT = np.bincount(_MAIN_BIN, minlength=16).astype(np.float32)


class Digit01Wave2Extractor(FeatureExtractor):
    """
    Left-digit specialist Wave-2 descriptor (820 float32 dims):
      - clahe_s [0:324]   : 32x32 CLAHE-normalized left-digit signed HOG
      - clahe_u [324:648] : 32x32 CLAHE-normalized left-digit unsigned HOG
      - gabor   [648:776] : 4-orient x 2-scale Gabor energy on 4x4 grid of 32x32 left digit
      - diag    [776:820] : Soft local-contrast diagonal/anti-diagonal & L/R band asymmetry projections
    """

    name = "digit01_w2"
    COMPONENT_SLICES = {
        "clahe_s": slice(0, 324),
        "clahe_u": slice(324, 648),
        "gabor": slice(648, 776),
        "diag": slice(776, 820),
    }

    def transform(self, images):
        images = list(images)
        if not images:
            return np.empty((0, 820), dtype=np.float32)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        hog_s = cv2.HOGDescriptor(
            (32, 32), (16, 16), (8, 8), (8, 8), 9, 1, -1, 0, 0.2, False, 64, True
        )
        hog_u = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
        out = np.empty((len(images), 820), dtype=np.float32)
        for i, im in enumerate(images):
            if im.shape[:2] != (64, 64):
                im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_LINEAR)
            left_g = cv2.cvtColor(
                cv2.resize(im[12:52, 8:40], (32, 32), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2GRAY,
            )
            left_cl = clahe.apply(left_g)

            f1 = hog_s.compute(left_cl).ravel()
            f2 = hog_u.compute(left_cl).ravel()

            lf = left_cl.astype(np.float32) / 255.0
            gab_parts = np.empty((8, 16), dtype=np.float32)
            for gi, kern in enumerate(_GABORS):
                resp = np.abs(cv2.filter2D(lf, cv2.CV_32F, kern))
                gab_parts[gi] = resp.reshape(4, 8, 4, 8).mean(axis=(1, 3)).ravel()
            f3 = gab_parts.ravel()

            ink_g = cv2.cvtColor(
                cv2.resize(im[14:50, 10:36], (32, 32), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            loc_m = cv2.GaussianBlur(ink_g, (9, 9), 2.5)
            loc_sq = cv2.GaussianBlur(ink_g * ink_g, (9, 9), 2.5)
            loc_s = np.sqrt(np.maximum(loc_sq - loc_m * loc_m, 0.0)) + 8.0
            soft = np.clip((loc_m - ink_g) / loc_s, 0.0, 2.0) * 0.5
            sflat = soft.ravel()
            anti_p = np.bincount(_ANTI_BIN, weights=sflat, minlength=16).astype(np.float32) / _ANTI_CNT
            main_p = np.bincount(_MAIN_BIN, weights=sflat, minlength=16).astype(np.float32) / _MAIN_CNT

            asym = []
            for b in (soft[0:10], soft[10:22], soft[22:32]):
                l_val = float(b[:, :16].mean())
                r_val = float(b[:, 16:].mean())
                asym.extend([l_val, r_val, l_val - r_val, (l_val - r_val) / (l_val + r_val + 1e-4)])
            f4 = np.concatenate([anti_p, main_p, np.asarray(asym, dtype=np.float32)])

            out[i, 0:324] = f1
            out[i, 324:648] = f2
            out[i, 648:776] = f3
            out[i, 776:820] = f4
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
