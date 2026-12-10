"""Spatial CIE LAB, normalized opponent chromaticity, and radial zone color descriptor."""
import cv2
import numpy as np

from .base import FeatureExtractor

_YY, _XX = np.mgrid[0:64, 0:64]
_RR = np.hypot(_XX - 31.5, _YY - 31.5)
_RADIAL_MASKS = [
    (_RR < 14.0),
    ((_RR >= 14.0) & (_RR < 22.0)),
    ((_RR >= 22.0) & (_RR < 30.0)),
    (_RR >= 30.0),
]
_RADIAL_IDX = [np.flatnonzero(m.ravel()) for m in _RADIAL_MASKS]
_RADIAL_Q25 = [len(idx) // 4 for idx in _RADIAL_IDX]
_RADIAL_Q75 = [(3 * len(idx)) // 4 for idx in _RADIAL_IDX]

_DISC_IDX = np.flatnonzero((_RR < 16.0).ravel())
_RING_IDX = np.flatnonzero(((_RR >= 19.0) & (_RR < 29.0)).ravel())
_CORN_IDX = np.flatnonzero((_RR >= 30.0).ravel())


class ColorSpatialExtractor(FeatureExtractor):
    """
    Spatial CIE LAB + Normalized Opponent Chromaticity + Radial Zone &
    Glare-Invariant Ring-vs-Disc Color Descriptor (232 float32 dims).
    """

    name = "color_spatial"

    def transform(self, images):
        images = list(images)
        if not images:
            return np.empty((0, 232), dtype=np.float32)
        out = np.empty((len(images), 232), dtype=np.float32)
        for i, im in enumerate(images):
            if im.shape[:2] != (64, 64):
                im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_LINEAR)
            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
            b_ch = im[:, :, 0].astype(np.float32)
            g_ch = im[:, :, 1].astype(np.float32)
            r_ch = im[:, :, 2].astype(np.float32)
            denom = r_ch + g_ch + b_ch + np.float32(12.0)

            rb = (r_ch - b_ch) / denom
            rg = (r_ch - g_ch) / denom
            gb = (g_ch - b_ch) / denom

            a_raw = lab[:, :, 1].astype(np.float32)
            b_raw = lab[:, :, 2].astype(np.float32)
            a_n = (a_raw - np.float32(128.0)) * np.float32(1.0 / 128.0)
            b_n = (b_raw - np.float32(128.0)) * np.float32(1.0 / 128.0)

            is_red = ((a_raw > 136.0) & (r_ch > b_ch + 10.0)).astype(np.float32)
            is_blue = ((b_raw < 120.0) & (b_ch > r_ch + 10.0)).astype(np.float32)

            maps7 = np.stack([a_n, b_n, rb, rg, gb, is_red, is_blue], axis=0)
            grid_mean = maps7.reshape(7, 4, 16, 4, 16).mean(axis=(2, 4)).reshape(7, 16).T.ravel()
            ab_cells = maps7[:2].reshape(2, 4, 16, 4, 16).transpose(1, 3, 0, 2, 4).reshape(16, 2, 256)
            grid_std = ab_cells.std(axis=2).ravel()

            flat7 = maps7.reshape(7, 4096)
            rad_means = np.empty((4, 7), dtype=np.float32)
            rad_quants = np.empty((4, 6), dtype=np.float32)
            for z, idx in enumerate(_RADIAL_IDX):
                sub7 = flat7[:, idx]
                rad_means[z] = sub7.mean(axis=1)
                q_part = np.partition(sub7[:3], (_RADIAL_Q25[z], _RADIAL_Q75[z]), axis=1)
                rad_quants[z, :3] = q_part[:, _RADIAL_Q25[z]]
                rad_quants[z, 3:] = q_part[:, _RADIAL_Q75[z]]

            log_rb = np.log((r_ch + np.float32(16.0)) / (b_ch + np.float32(16.0)))
            cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
            cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
            opp_sat = (r_ch - b_ch) / (cmax - cmin + np.float32(16.0))

            maps5 = np.stack([a_n, b_n, rb, log_rb, opp_sat], axis=0).reshape(5, 4096)
            m_disc = maps5[:, _DISC_IDX].mean(axis=1)
            m_ring = maps5[:, _RING_IDX].mean(axis=1)
            m_corn = maps5[:, _CORN_IDX].mean(axis=1)

            chroma = np.hypot(a_n, b_n).ravel() + np.float32(1e-6)
            cos_h = a_n.ravel() / chroma
            sin_h = b_n.ravel() / chroma
            hc_disc = np.array([
                (cos_h[_DISC_IDX] * chroma[_DISC_IDX]).mean(),
                (sin_h[_DISC_IDX] * chroma[_DISC_IDX]).mean(),
            ], dtype=np.float32)
            hc_ring = np.array([
                (cos_h[_RING_IDX] * chroma[_RING_IDX]).mean(),
                (sin_h[_RING_IDX] * chroma[_RING_IDX]).mean(),
            ], dtype=np.float32)
            hc_corn = np.array([
                (cos_h[_CORN_IDX] * chroma[_CORN_IDX]).mean(),
                (sin_h[_CORN_IDX] * chroma[_CORN_IDX]).mean(),
            ], dtype=np.float32)

            z_feats = np.concatenate([m_disc[3:], hc_disc, m_ring[3:], hc_ring, m_corn[3:], hc_corn])
            diff_rd = np.concatenate([m_ring - m_disc, hc_ring - hc_disc])
            diff_dc = np.concatenate([m_disc - m_corn, hc_disc - hc_corn])
            quad_lr = log_rb.reshape(2, 32, 2, 32).mean(axis=(1, 3)).ravel()
            quad_os = opp_sat.reshape(2, 32, 2, 32).mean(axis=(1, 3)).ravel()
            glob_rb = np.array([
                float(((r_ch > b_ch + 12.0) & (a_n > 0.05)).mean()),
                float(((b_ch > r_ch + 12.0) & (b_n < -0.05)).mean()),
            ], dtype=np.float32)

            out[i, :112] = grid_mean
            out[i, 112:144] = grid_std
            out[i, 144:172] = rad_means.ravel()
            out[i, 172:196] = rad_quants.ravel()
            out[i, 196:232] = np.concatenate([z_feats, diff_rd, diff_dc, quad_lr, quad_os, glob_rb])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
