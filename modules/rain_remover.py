"""
rain_remover.py
===============
Pure-float32 Classical CV directional rain detection and streak removal.

Follows the exact two-method architectural contract of glare_remover.py and
occlusion_remover.py:
  1. detect_rain(bgr) -> (has_rain, info_dict)
  2. remove_rain(bgr, check_first=True, detection_info=None, return_stages=False)

Physical Model:
  Translucent rain streaks add narrow, optically blurred, parallel bright
  achromatic excess aligned along a dominant tilt angle theta* within
  [-max_tilt_deg, +max_tilt_deg] of vertical:
      I_obs(x, y, c) = k * I_true(x, y, c) + R_theta(x, y) * [1, 1, 1]

Method Overview (zero dataset-specific shortcuts; zero max-value checks):
  1. Geodesic White-Surface Plateau Protection: reconstructs connected neutral-
     bright sign plateaus and enclosed white digit holes ("0", "8", "6", "9")
     without admitting narrow 1-3 px rain streaks as plateaus.
  2. Subpixel Directional Chroma-Conserving Ridge Scoring: uses bilinearly
     shifted subpixel perpendicular stencils (free of integer-rounding angular
     bias) and channel-covariance chroma conservation to locate true parallel
     achromatic ridges across [-max_tilt_deg, +max_tilt_deg].
  3. Inner-Disc Coherence & Spatial Distribution Gate: verifies directional
     anisotropy, inner-disc ridge energy, outer-vs-inner presence for vertical
     angles (rejecting clean inter-digit gaps and edge-only background bars),
     and multi-quadrant dash spread.
  4. Anisotropic Hysteresis Mask + White-Protected Luma-Guarded Telea Removal:
     grows validated streak cores into low-contrast tips and Gaussian flanks
     while shielding colored painted glyphs, then reconstructs clean background
     via Telea inpainting with white-plateau floor protection and downward luma
     gating so dark digits stay crisp and streaks vanish at full 100% strength.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


def _build_tangent_kernel_bank() -> (
    Dict[int, Tuple[float, float, float, float, np.ndarray]]
):
    """Precompute pickle-safe unit tangents, normals, and 5x5 line kernels (2-deg step)."""
    bank: Dict[int, Tuple[float, float, float, float, np.ndarray]] = {}
    ksize = 5
    half_len = 2.0
    sigma = 1.4
    c = 0.5 * (ksize - 1)
    for deg in range(-90, 91, 2):
        th = float(np.deg2rad(deg))
        ty, tx = float(np.cos(th)), float(np.sin(th))
        ny, nx = float(-np.sin(th)), float(np.cos(th))
        k = np.zeros((ksize, ksize), dtype=np.float32)
        for t in np.linspace(-half_len, half_len, 9):
            y = c + float(t) * ty
            x = c + float(t) * tx
            y0, x0 = int(np.floor(y)), int(np.floor(x))
            wy, wx = y - y0, x - x0
            w = float(np.exp(-0.5 * (float(t) / sigma) ** 2))
            for dy_i, wwy in ((0, 1.0 - wy), (1, wy)):
                for dx_i, wwx in ((0, 1.0 - wx), (1, wx)):
                    if 0 <= y0 + dy_i < ksize and 0 <= x0 + dx_i < ksize:
                        k[y0 + dy_i, x0 + dx_i] += np.float32(w * wwy * wwx)
        k_sum = float(k.sum())
        if k_sum > 1e-6:
            k /= np.float32(k_sum)
        bank[deg] = (ty, tx, ny, nx, k)
    return bank


_TANGENT_KERNEL_BANK: Dict[int, Tuple[float, float, float, float, np.ndarray]] = (
    _build_tangent_kernel_bank()
)


def _shift_f(
    arr: np.ndarray,
    h: int,
    w: int,
    dy: float,
    dx: float,
    border_mode: int = cv2.BORDER_REPLICATE,
) -> np.ndarray:
    """Subpixel bilinear translation sampling arr at (y + dy, x + dx)."""
    mat = np.array([[1.0, 0.0, -float(dx)], [0.0, 1.0, -float(dy)]], dtype=np.float32)
    return cv2.warpAffine(
        arr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0.0,
    )


class DirectionalRainRemover:
    """Classical CV subpixel directional rain detector and streak remover."""

    def __init__(
        self,
        max_tilt_deg: float = 62.0,
        min_step: float = 8.5,
        achrom_spr_slope: float = 0.40,
        achrom_spr_base: float = 9.5,
        ridge_thr: float = 8.5,
        coarse_min_energy: float = 0.85,
        min_valid_energy: float = 1.90,
        min_inner_energy: float = 1.50,
        min_anisotropy: float = 1.75,
        min_energy_aniso_prod: float = 2.85,
        min_vertical_outer_energy: float = 0.60,
        min_vertical_anisotropy: float = 2.10,
        max_work_frac: float = 0.25,
    ) -> None:
        self.max_tilt_deg = float(max_tilt_deg)
        self.min_step = float(min_step)
        self.achrom_spr_slope = float(achrom_spr_slope)
        self.achrom_spr_base = float(achrom_spr_base)
        self.ridge_thr = float(ridge_thr)
        self.coarse_min_energy = float(coarse_min_energy)
        self.min_valid_energy = float(min_valid_energy)
        self.min_inner_energy = float(min_inner_energy)
        self.min_anisotropy = float(min_anisotropy)
        self.min_energy_aniso_prod = float(min_energy_aniso_prod)
        self.min_vertical_outer_energy = float(min_vertical_outer_energy)
        self.min_vertical_anisotropy = float(min_vertical_anisotropy)
        self.max_work_frac = float(max_work_frac)

    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}."
            )

    @staticmethod
    def _compute_white_surface_floor(
        img_max: np.ndarray,
        img_min: np.ndarray,
        img_luma: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Geodesically reconstruct neutral-bright sign plateaus and enclosed white
        digit holes so clean white interiors are protected while rain streaks are ignored.
        """
        h, w = img_luma.shape
        mn = min(h, w)
        chroma = img_max - img_min
        ksz = 3 if mn < 40 else (5 if mn < 85 else 7)
        opened = cv2.morphologyEx(
            img_luma, cv2.MORPH_OPEN, np.ones((ksz, ksz), dtype=np.uint8)
        )
        p90 = float(np.percentile(img_luma, 90.0))
        if p90 < 75.0:
            z = np.zeros((h, w), dtype=np.float32)
            return z, z, np.zeros((h, w), dtype=bool)

        seed = (opened >= max(0.75 * p90, 92.0)) & (chroma <= 58.0)
        if not seed.any():
            z = np.zeros((h, w), dtype=np.float32)
            return z, z, np.zeros((h, w), dtype=bool)

        pass_mask = ((img_luma >= max(0.68 * p90, 84.0)) & (chroma <= 64.0)).astype(
            np.uint8
        )
        n_cc, lbl = cv2.connectedComponents(pass_mask, connectivity=8)
        seed_ids = np.unique(lbl[seed])
        seed_ids = seed_ids[seed_ids > 0]
        if len(seed_ids) == 0:
            z = np.zeros((h, w), dtype=np.float32)
            return z, z, np.zeros((h, w), dtype=bool)

        lut = np.zeros(n_cc, dtype=bool)
        lut[seed_ids] = True
        conn_u8 = lut[lbl].astype(np.uint8)

        c_sz = 7 if mn < 45 else (11 if mn < 85 else 15)
        closed = cv2.morphologyEx(
            conn_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c_sz, c_sz)),
        )
        enclosed_white = (closed > 0) & (conn_u8 == 0) & (pass_mask > 0)
        conn_bool = (conn_u8 > 0) | enclosed_white

        if mn >= 42:
            conn_bool = (
                cv2.dilate(
                    conn_bool.astype(np.uint8),
                    np.ones((3, 3), dtype=np.uint8),
                    iterations=1,
                )
                > 0
            )

        d_sz = 5 if mn < 45 else (7 if mn < 85 else 9)
        n_it = 1 if mn < 55 else 2
        white_ref = cv2.dilate(
            opened, np.ones((d_sz, d_sz), dtype=np.uint8), iterations=n_it
        ).astype(np.float32)
        if enclosed_white.any():
            wr_hole = cv2.dilate(
                opened, np.ones((c_sz, c_sz), dtype=np.uint8), iterations=1
            ).astype(np.float32)
            white_ref = np.where(
                enclosed_white, np.maximum(white_ref, wr_hole), white_ref
            )

        white_floor = np.where(
            conn_bool, np.float32(0.86) * white_ref, np.float32(0.0)
        ).astype(np.float32)
        return white_floor, white_ref, conn_bool

    def _side_step_vec(
        self,
        img_f: np.ndarray,
        side: np.ndarray,
        ceil_thr: float,
        img_max: np.ndarray,
        img_min: np.ndarray,
    ) -> np.ndarray:
        """Vectorized one-sided chroma-conserving positive ridge step."""
        d = img_f - side
        d0, d1, d2c = d[..., 0], d[..., 1], d[..., 2]
        d_min = np.minimum(d0, np.minimum(d1, d2c))
        d_max = np.maximum(d0, np.maximum(d1, d2c))
        d_med = (d0 + d1 + d2c) - d_min - d_max
        spr3 = d_max - d_min

        s0, s1, s2 = side[..., 0], side[..., 1], side[..., 2]
        s_max = np.maximum(s0, np.maximum(s1, s2))
        s_min = np.minimum(s0, np.minimum(s1, s2))
        s_chroma = s_max - s_min

        s_mean = (s0 + s1 + s2) * np.float32(1.0 / 3.0)
        i_mean = (
            img_f[..., 0] + img_f[..., 1] + img_f[..., 2]
        ) * np.float32(1.0 / 3.0)
        ds0, ds1, ds2 = s0 - s_mean, s1 - s_mean, s2 - s_mean
        di0 = img_f[..., 0] - i_mean
        di1 = img_f[..., 1] - i_mean
        di2 = img_f[..., 2] - i_mean
        s_var = ds0 * ds0 + ds1 * ds1 + ds2 * ds2
        cov_si = ds0 * di0 + ds1 * di1 + ds2 * di2

        d2_uncl = np.float32(0.5) * (d_med + d_max)
        spr2_uncl = d_max - d_med

        ceil_clip = (img_max >= np.float32(ceil_thr)) & (
            (cov_si >= np.float32(120.0)) | (d2_uncl >= np.float32(55.0))
        )
        step = np.where(ceil_clip, d2_uncl, d_med)
        spr = np.where(ceil_clip, spr2_uncl, spr3)

        all_sat = img_min >= np.float32(ceil_thr)
        opaque_paint = (
            (s_chroma >= np.float32(14.0))
            & (~all_sat)
            & (cov_si < np.float32(0.54) * s_var)
        )
        added_color = (img_max - img_min) > (s_chroma + np.float32(22.0))

        ok = (
            (~opaque_paint)
            & (~added_color)
            & (d_min >= np.float32(-3.0))
            & (step >= np.float32(self.min_step))
            & (
                spr
                <= np.float32(self.achrom_spr_slope) * step
                + np.float32(self.achrom_spr_base)
            )
        )
        return np.where(ok, step, np.float32(0.0))

    def _score_angle_vec(
        self,
        img_f: np.ndarray,
        h: int,
        w: int,
        deg: int,
        is_white_plateau: np.ndarray,
        ceil_thr: float,
        img_max: np.ndarray,
        img_min: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        """Compute subpixel directional two-sided ridge energy and map at angle deg."""
        _, _, ny, nx, k_par = _TANGENT_KERNEL_BANK[deg]
        radii = (1.6, 2.8, 4.2)
        L_arr = np.stack([_shift_f(img_f, h, w, -r * ny, -r * nx) for r in radii], axis=0)
        R_arr = np.stack([_shift_f(img_f, h, w, r * ny, r * nx) for r in radii], axis=0)

        sL_arr = self._side_step_vec(
            img_f[None], L_arr, ceil_thr, img_max[None], img_min[None]
        )
        sR_arr = self._side_step_vec(
            img_f[None], R_arr, ceil_thr, img_max[None], img_min[None]
        )

        min_st = np.float32(self.min_step)
        best_step = np.zeros((h, w), dtype=np.float32)
        for i in range(3):
            sL, L = sL_arr[i], L_arr[i]
            for j in range(3):
                if i + j > 3:
                    continue
                sR, R = sR_arr[j], R_arr[j]
                both_ok = (sL >= min_st) & (sR >= min_st) & (~is_white_plateau)
                min_s = np.minimum(sL, sR)
                mean_s = np.float32(0.5) * (sL + sR)
                lr_d = np.maximum(
                    np.abs(L[:, :, 0] - R[:, :, 0]),
                    np.maximum(
                        np.abs(L[:, :, 1] - R[:, :, 1]),
                        np.abs(L[:, :, 2] - R[:, :, 2]),
                    ),
                )
                sym_ok = lr_d <= (np.float32(0.88) * mean_s + np.float32(26.0))
                best_step = np.maximum(
                    best_step,
                    np.where(both_ok & sym_ok, np.sqrt(min_s * mean_s), np.float32(0.0)),
                )

        par_mean = cv2.filter2D(
            best_step, cv2.CV_32F, k_par, borderType=cv2.BORDER_REPLICATE
        )
        par_supp = cv2.filter2D(
            (best_step >= min_st).astype(np.float32),
            cv2.CV_32F,
            k_par,
            borderType=cv2.BORDER_REPLICATE,
        )
        ridge = np.where(par_supp >= np.float32(0.42), par_mean, np.float32(0.0))
        energy = float(np.mean(np.maximum(np.float32(0.0), ridge - np.float32(6.5))))
        return energy, ridge

    def _extract_valid_streaks(
        self,
        top_ridge: np.ndarray,
        top_deg: int,
        is_white_plateau: np.ndarray,
        yy: np.ndarray,
        xx: np.ndarray,
    ) -> Tuple[np.ndarray, int, int, int, np.ndarray]:
        """Extract elongated parallel streak components and spatial distribution metrics."""
        h, w = top_ridge.shape
        core = (top_ridge >= np.float32(self.ridge_thr)) & (~is_white_plateau)
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(
            core.astype(np.uint8), connectivity=8
        )
        ty, tx, ny, nx, _ = _TANGENT_KERNEL_BANK[top_deg]

        t_coord = yy * np.float32(ty) + xx * np.float32(tx)
        n_coord = yy * np.float32(ny) + xx * np.float32(nx)

        cy0, cx0 = 0.5 * (h - 1.0), 0.5 * (w - 1.0)
        r2_norm = ((yy - cy0) / max(0.5 * h, 1.0)) ** 2 + (
            (xx - cx0) / max(0.5 * w, 1.0)
        ) ** 2
        disc_mask = r2_norm <= (0.72 ** 2)

        valid_mask = np.zeros((h, w), dtype=bool)
        n_streaks = 0
        inner_streaks = 0
        quad_hits = set()
        hy, hx = h // 2, w // 2

        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 3:
                continue
            cm = lbl == cid
            tc = t_coord[cm]
            nc = n_coord[cm]
            length = float(tc.max() - tc.min()) + 1.0
            width = float(nc.max() - nc.min()) + 1.0
            aspect = length / max(width, 1.0)

            if length < 2.5 or (width > 8.5 and aspect < 1.2):
                continue
            inner_px = int((cm & disc_mask).sum())
            if abs(top_deg) <= 12 and length > max(16.0, 0.22 * h) and inner_px < 3:
                continue
            if (
                length > max(28.0, 0.48 * max(h, w))
                and width <= 4.5
                and abs(top_deg) <= 12
            ):
                continue

            valid_mask |= cm
            n_streaks += 1
            if cm[:hy, :hx].any():
                quad_hits.add((0, 0))
            if cm[:hy, hx:].any():
                quad_hits.add((0, 1))
            if cm[hy:, :hx].any():
                quad_hits.add((1, 0))
            if cm[hy:, hx:].any():
                quad_hits.add((1, 1))
            if inner_px >= 3:
                inner_streaks += 1

        return valid_mask, n_streaks, len(quad_hits), inner_streaks, disc_mask

    def detect_rain(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Detect whether `bgr` exhibits directional bright rain streaks.

        Returns
        -------
        has_rain : bool
        info : dict with scalar diagnostics (`cue`, `angle_deg`, `top_energy`, etc.)
        """
        self._validate_bgr(bgr)
        h, w = bgr.shape[:2]
        mn = min(h, w)
        if mn < 16:
            return False, {
                "has_rain": False,
                "cue": "too_small",
                "angle_deg": 0,
                "top_energy": 0.0,
                "inner_energy": 0.0,
                "outer_energy": 0.0,
                "ref_energy": 0.0,
                "aniso": 0.0,
                "n_streaks": 0,
                "quads": 0,
                "inner_streaks": 0,
                "streak_frac": 0.0,
            }

        img_f = bgr.astype(np.float32)
        img_max = np.maximum(
            img_f[:, :, 0], np.maximum(img_f[:, :, 1], img_f[:, :, 2])
        )
        img_min = np.minimum(
            img_f[:, :, 0], np.minimum(img_f[:, :, 1], img_f[:, :, 2])
        )
        img_luma = (
            img_f[:, :, 0] + img_f[:, :, 1] + img_f[:, :, 2]
        ) * np.float32(1.0 / 3.0)
        _, white_ref, white_conn = self._compute_white_surface_floor(
            img_max, img_min, img_luma
        )
        is_white_plateau = white_conn & (img_luma < (white_ref + np.float32(9.0)))
        img_p99 = float(np.percentile(img_max, 99.0))
        ceil_thr = max(img_p99 - 6.0, 165.0)

        coarse_degs = [-54, -36, -18, 0, 18, 36, 54, -80, 80]
        res: Dict[int, Tuple[float, np.ndarray]] = {
            d: self._score_angle_vec(
                img_f, h, w, d, is_white_plateau, ceil_thr, img_max, img_min
            )
            for d in coarse_degs
        }

        cand_rain_degs = [d for d in coarse_degs if abs(d) <= self.max_tilt_deg]
        if not cand_rain_degs:
            cand_rain_degs = [0]
        best_c = max(cand_rain_degs, key=lambda d: res[d][0])
        if res[best_c][0] < self.coarse_min_energy:
            return False, {
                "has_rain": False,
                "cue": "low_coarse_energy",
                "angle_deg": int(best_c),
                "top_energy": float(res[best_c][0]),
                "inner_energy": 0.0,
                "outer_energy": 0.0,
                "ref_energy": 0.0,
                "aniso": 0.0,
                "n_streaks": 0,
                "quads": 0,
                "inner_streaks": 0,
                "streak_frac": 0.0,
            }

        for delta in (-12, -6, 6, 12):
            d_nb = best_c + delta
            if (
                abs(d_nb) <= self.max_tilt_deg
                and d_nb in _TANGENT_KERNEL_BANK
                and d_nb not in res
            ):
                res[d_nb] = self._score_angle_vec(
                    img_f, h, w, d_nb, is_white_plateau, ceil_thr, img_max, img_min
                )

        valid_rain_degs = [d for d in res.keys() if abs(d) <= self.max_tilt_deg]
        top_deg = max(valid_rain_degs, key=lambda d: res[d][0])

        # Fine 2-deg refinement around top_deg so near-vertical streaks align cleanly
        for delta in (-4, -2, 2, 4):
            d_nb = top_deg + delta
            if (
                abs(d_nb) <= self.max_tilt_deg
                and d_nb in _TANGENT_KERNEL_BANK
                and d_nb not in res
            ):
                res[d_nb] = self._score_angle_vec(
                    img_f, h, w, d_nb, is_white_plateau, ceil_thr, img_max, img_min
                )

        valid_rain_degs = [d for d in res.keys() if abs(d) <= self.max_tilt_deg]
        top_deg = max(valid_rain_degs, key=lambda d: res[d][0])
        top_e, top_ridge = res[top_deg]

        orth_deg = top_deg + 90 if top_deg <= 0 else top_deg - 90
        orth_deg = int(round(orth_deg / 2.0) * 2)
        if orth_deg not in res and orth_deg in _TANGENT_KERNEL_BANK:
            res[orth_deg] = self._score_angle_vec(
                img_f, h, w, orth_deg, is_white_plateau, ceil_thr, img_max, img_min
            )

        far_energies = [
            res[d][0]
            for d in res.keys()
            if min(abs(d - top_deg), 180 - abs(d - top_deg)) >= 45
        ]
        ref_e = float(np.median(far_energies)) if far_energies else 0.0
        aniso = top_e / max(ref_e, 0.10)

        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        valid_mask, n_streaks, quads, inner_streaks, disc_mask = (
            self._extract_valid_streaks(
                top_ridge, top_deg, is_white_plateau, yy, xx
            )
        )

        vr = np.where(valid_mask, top_ridge, np.float32(0.0))
        valid_e = float(np.mean(np.maximum(np.float32(0.0), vr - np.float32(6.5))))
        inner_e = float(
            np.mean(np.maximum(np.float32(0.0), vr[disc_mask] - np.float32(6.5)))
        )
        outer_e = float(
            np.mean(np.maximum(np.float32(0.0), vr[~disc_mask] - np.float32(6.5)))
        )

        vert_digit_only = (abs(top_deg) <= 12) and (
            (outer_e < self.min_vertical_outer_energy)
            or (aniso < self.min_vertical_anisotropy)
        )
        min_inner = 1 if mn <= 44 else 2
        has_rain = (
            valid_e >= self.min_valid_energy
            and inner_e >= self.min_inner_energy
            and aniso >= self.min_anisotropy
            and (valid_e * aniso) >= self.min_energy_aniso_prod
            and (not vert_digit_only)
            and n_streaks >= 2
            and quads >= 2
            and inner_streaks >= min_inner
        )

        info: Dict[str, Any] = {
            "has_rain": bool(has_rain),
            "cue": f"rain_{top_deg}deg" if has_rain else "skip",
            "angle_deg": int(top_deg),
            "top_energy": float(valid_e),
            "inner_energy": float(inner_e),
            "outer_energy": float(outer_e),
            "ref_energy": float(ref_e),
            "aniso": float(aniso),
            "n_streaks": int(n_streaks),
            "quads": int(quads),
            "inner_streaks": int(inner_streaks),
            "streak_frac": float(valid_mask.mean()),
        }
        return bool(has_rain), info

    def remove_rain(
        self,
        bgr: np.ndarray,
        check_first: bool = True,
        detection_info: Optional[Dict[str, Any]] = None,
        return_stages: bool = False,
    ) -> Union[
        np.ndarray, Tuple[np.ndarray, List[np.ndarray], List[str], Dict[str, Any]]
    ]:
        """
        Remove directional bright rain streaks from `bgr` at full 100% strength.

        Parameters
        ----------
        bgr : np.ndarray (H, W, 3) uint8
        check_first : bool, default True
            When True, run `detect_rain` first and return an unmodified copy if negative.
        detection_info : Optional[Dict[str, Any]], default None
            Optional dictionary previously returned by `detect_rain(bgr)` to avoid
            redundant multi-angle scanning.
        return_stages : bool, default False
            When True, also return `(stages_rgb, titles, info)` for inspection.
        """
        self._validate_bgr(bgr)
        h, w = bgr.shape[:2]
        mn = min(h, w)

        if detection_info is None:
            has_rain, info = self.detect_rain(bgr)
        else:
            info = dict(detection_info)
            has_rain = bool(info.get("has_rain", False))

        if (check_first and not has_rain) or mn < 16:
            clean = bgr.copy()
            info.setdefault("work_frac", 0.0)
            if not return_stages:
                return clean
            rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
            zero_gray = np.zeros((h, w), dtype=np.uint8)
            dim_rgb = np.clip(rgb.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
            deg_s = int(info.get("angle_deg", 0))
            stages = [zero_gray, dim_rgb, rgb]
            titles = [
                f"1. Ridge ({deg_s}d)",
                "2. Mask (0.0%)",
                "3. Inpainted BG",
            ]
            return clean, stages, titles, info

        img_f = bgr.astype(np.float32)
        img_max = np.maximum(
            img_f[:, :, 0], np.maximum(img_f[:, :, 1], img_f[:, :, 2])
        )
        img_min = np.minimum(
            img_f[:, :, 0], np.minimum(img_f[:, :, 1], img_f[:, :, 2])
        )
        img_luma = (
            img_f[:, :, 0] + img_f[:, :, 1] + img_f[:, :, 2]
        ) * np.float32(1.0 / 3.0)
        white_floor, white_ref, white_conn = self._compute_white_surface_floor(
            img_max, img_min, img_luma
        )
        is_white_plateau = white_conn & (img_luma < (white_ref + np.float32(9.0)))
        img_p99 = float(np.percentile(img_max, 99.0))
        ceil_thr = max(img_p99 - 6.0, 165.0)

        top_deg = int(info.get("angle_deg", 0))
        if top_deg not in _TANGENT_KERNEL_BANK:
            top_deg = min(
                _TANGENT_KERNEL_BANK.keys(), key=lambda d: abs(d - top_deg)
            )

        _, top_ridge = self._score_angle_vec(
            img_f, h, w, top_deg, is_white_plateau, ceil_thr, img_max, img_min
        )

        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        valid_mask, _, _, _, _ = self._extract_valid_streaks(
            top_ridge, top_deg, is_white_plateau, yy, xx
        )
        if not valid_mask.any():
            valid_mask = (top_ridge >= np.float32(self.ridge_thr)) & (
                ~is_white_plateau
            )

        ty, tx, ny, nx, k_par = _TANGENT_KERNEL_BANK[top_deg]

        # 1. Tangent closing bridges micro-gaps inside individual streaks
        k_t = np.zeros((5, 5), dtype=np.uint8)
        for s in np.linspace(-2.0, 2.0, 9):
            yi = int(round(2.0 + float(s) * ty))
            xi = int(round(2.0 + float(s) * tx))
            if 0 <= yi < 5 and 0 <= xi < 5:
                k_t[yi, xi] = 1
        grown = cv2.morphologyEx(valid_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_t) > 0

        # 2. Rough perpendicular clean baseline for flank growth and glyph protection
        samps_bgr = [
            _shift_f(img_f, h, w, float(s) * ny, float(s) * nx)
            for s in (-6, -5, -4, -3, 3, 4, 5, 6)
        ]
        rough_bg = np.partition(np.stack(samps_bgr, axis=0), 2, axis=0)[2]
        rough_luma = (
            rough_bg[:, :, 0] + rough_bg[:, :, 1] + rough_bg[:, :, 2]
        ) * np.float32(1.0 / 3.0)

        b0, b1, b2 = rough_bg[:, :, 0], rough_bg[:, :, 1], rough_bg[:, :, 2]
        b_ch = np.maximum(b0, np.maximum(b1, b2)) - np.minimum(
            b0, np.minimum(b1, b2)
        )
        db0, db1, db2 = b0 - rough_luma, b1 - rough_luma, b2 - rough_luma
        di0 = img_f[:, :, 0] - img_luma
        di1 = img_f[:, :, 1] - img_luma
        di2 = img_f[:, :, 2] - img_luma
        b_var = db0 * db0 + db1 * db1 + db2 * db2
        cov_bi = db0 * di0 + db1 * di1 + db2 * di2
        all_sat = img_min >= np.float32(ceil_thr)

        diff_r = img_f - rough_bg
        dr0, dr1, dr2 = diff_r[:, :, 0], diff_r[:, :, 1], diff_r[:, :, 2]
        dr_min = np.minimum(dr0, np.minimum(dr1, dr2))
        dr_max = np.maximum(dr0, np.maximum(dr1, dr2))
        dr_med = (dr0 + dr1 + dr2) - dr_min - dr_max
        dr_spr = dr_max - dr_min

        red_drop = (
            (b2 > b0 + np.float32(12.0))
            & (img_max >= np.float32(165.0))
            & (dr_min >= np.float32(20.0))
        )
        opaque_glyph = (
            (b_ch >= np.float32(14.0))
            & (~all_sat)
            & (~red_drop)
            & (cov_bi < np.float32(0.56) * b_var)
        )
        is_streak_flank = (
            (dr_min >= np.float32(-3.5))
            & (dr_med >= np.float32(7.0))
            & (dr_spr <= np.float32(0.48) * dr_med + np.float32(13.0))
            & (~is_white_plateau)
            & (~opaque_glyph)
        )

        # 3. Anisotropic hysteresis growth + border-tip tangent extrapolation
        #    Keep expansion conservative on small crops (<40 px) to avoid smearing thin digits.
        n_hyst = 1 if mn < 40 else 2
        n_bext = 0 if mn < 40 else 3

        work = grown.copy()
        for _ in range(n_hyst):
            wf = work.astype(np.float32)
            nb = (
                (_shift_f(wf, h, w, -ny, -nx, cv2.BORDER_CONSTANT) > np.float32(0.25))
                | (_shift_f(wf, h, w, ny, nx, cv2.BORDER_CONSTANT) > np.float32(0.25))
                | (_shift_f(wf, h, w, -ty, -tx, cv2.BORDER_CONSTANT) > np.float32(0.25))
                | (_shift_f(wf, h, w, ty, tx, cv2.BORDER_CONSTANT) > np.float32(0.25))
            )
            new_w = work | (nb & is_streak_flank)
            if np.array_equal(new_w, work):
                break
            work = new_w

        if mn >= 40:
            b_m = min(4, mn // 4)
            border_band = np.zeros((h, w), dtype=bool)
            if b_m > 0:
                border_band[:b_m, :] = True
                border_band[-b_m:, :] = True
                border_band[:, :b_m] = True
                border_band[:, -b_m:] = True
            luma_p65 = float(np.percentile(img_luma, 65.0))
            border_cand = (
                border_band
                & (~is_white_plateau)
                & (~opaque_glyph)
                & (
                    (img_luma >= rough_luma + np.float32(4.0))
                    | (img_luma >= np.float32(max(luma_p65, 85.0)))
                )
            )
            for _ in range(n_bext):
                wf = work.astype(np.float32)
                nb_tan = (
                    _shift_f(wf, h, w, -ty, -tx, cv2.BORDER_CONSTANT) > np.float32(0.20)
                ) | (_shift_f(wf, h, w, ty, tx, cv2.BORDER_CONSTANT) > np.float32(0.20))
                new_w = work | (nb_tan & (is_streak_flank | border_cand))
                if np.array_equal(new_w, work):
                    break
                work = new_w

            border_dil = (
                cv2.dilate(
                    work.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                    iterations=1,
                )
                > 0
            )
            work = work | (border_dil & border_cand)

            # Final 1-px skirt capture for residual Gaussian halo
            dil1 = (
                cv2.dilate(
                    work.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                    iterations=1,
                )
                > 0
            )
            work = work | (
                dil1
                & (img_luma >= rough_luma + np.float32(2.5))
                & (~is_white_plateau)
                & (~opaque_glyph)
            )

        if float(work.mean()) > self.max_work_frac:
            work = valid_mask.copy()

        # 4. Telea background + edge-preserving physical achromatic unblending
        rad = 2 if mn < 40 else (3 if mn < 45 else 4)
        bg_telea = cv2.inpaint(
            bgr, work.astype(np.uint8) * 255, rad, cv2.INPAINT_TELEA
        ).astype(np.float32)
        bg_telea = np.where(
            white_conn[:, :, None],
            np.maximum(bg_telea, white_floor[:, :, None]),
            bg_telea,
        )

        wf = work.astype(np.float32)
        alpha_core = np.float32(0.95 if mn < 40 else 1.0)
        alpha = np.where(
            work,
            alpha_core,
            cv2.GaussianBlur(wf, (3, 3), 0.7),
        ).astype(np.float32)
        bg_luma = (
            bg_telea[:, :, 0] + bg_telea[:, :, 1] + bg_telea[:, :, 2]
        ) * np.float32(1.0 / 3.0)
        tgt_telea = np.where(
            (bg_luma <= img_luma)[:, :, None],
            bg_telea,
            np.minimum(img_f, bg_telea),
        )

        diff_t = np.maximum(np.float32(0.0), img_f - bg_telea)
        dt0, dt1, dt2 = diff_t[:, :, 0], diff_t[:, :, 1], diff_t[:, :, 2]
        r_min = np.minimum(dt0, np.minimum(dt1, dt2))
        r_max = np.maximum(dt0, np.maximum(dt1, dt2))
        r_med = (dt0 + dt1 + dt2) - r_min - r_max
        r_par = cv2.filter2D(
            np.where(work, r_med, np.float32(0.0)).astype(np.float32),
            cv2.CV_32F,
            k_par,
        ) / np.maximum(cv2.filter2D(wf, cv2.CV_32F, k_par), np.float32(0.25))
        r_safe = np.minimum(
            r_par, np.maximum(np.float32(0.0), img_luma - bg_luma) + np.float32(8.0)
        )
        sub = np.clip(img_f - r_safe[:, :, None], 0.0, 255.0)
        sub = np.where(
            white_conn[:, :, None],
            np.maximum(sub, white_floor[:, :, None]),
            sub,
        )

        bg_ch = bg_telea.max(axis=2) - bg_telea.min(axis=2)
        im_ch = img_max - img_min
        desat_w = np.clip(
            (bg_ch - im_ch - np.float32(10.0)) / np.float32(28.0), 0.0, 1.0
        )
        clip_w = np.clip(
            (img_max - np.float32(ceil_thr - 25.0)) / np.float32(25.0), 0.0, 1.0
        )
        cy0, cx0 = 0.5 * (h - 1.0), 0.5 * (w - 1.0)
        r2 = ((yy - cy0) / max(0.5 * h, 1.0)) ** 2 + (
            (xx - cx0) / max(0.5 * w, 1.0)
        ) ** 2
        in_w = 0.10 if mn < 40 else 0.20
        out_w = 0.50 if mn < 40 else 0.80
        base_w = np.where(
            r2 > (0.78 ** 2), np.float32(out_w), np.float32(in_w)
        ).astype(np.float32)
        dc_scale = np.float32(0.50 if mn < 40 else 1.0)
        w_t = np.maximum(base_w, dc_scale * np.maximum(desat_w, clip_w))
        tgt = (np.float32(1.0) - w_t[:, :, None]) * sub + w_t[:, :, None] * tgt_telea
        out_f = img_f * (np.float32(1.0) - alpha[:, :, None]) + tgt * alpha[:, :, None]

        final_bgr = np.clip(np.round(out_f), 0.0, 255.0).astype(np.uint8)
        info["work_frac"] = float(work.mean())

        if not return_stages:
            return final_bgr

        ridge_u8 = np.clip(top_ridge * np.float32(4.0), 0.0, 255.0).astype(np.uint8)
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        mask_vis = rgb_orig * np.float32(0.55)
        flank_only = work & (~valid_mask)
        mask_vis[flank_only] = np.array([255.0, 210.0, 40.0], dtype=np.float32)
        mask_vis[valid_mask] = np.array([0.0, 240.0, 255.0], dtype=np.float32)
        mask_u8 = np.clip(np.round(mask_vis), 0.0, 255.0).astype(np.uint8)

        bg_rgb = cv2.cvtColor(
            np.clip(np.round(bg_telea), 0.0, 255.0).astype(np.uint8),
            cv2.COLOR_BGR2RGB,
        )
        work_pct = 100.0 * float(work.mean())
        stages = [ridge_u8, mask_u8, bg_rgb]
        titles = [
            f"1. Ridge ({top_deg}d)",
            f"2. Mask ({work_pct:.1f}%)",
            "3. Inpainted BG",
        ]
        return final_bgr, stages, titles, info

    # Uniform pipeline aliases
    def detect(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Alias for `detect_rain(bgr)`."""
        return self.detect_rain(bgr)

    def treat(self, bgr: np.ndarray) -> np.ndarray:
        """Gated single-call treatment alias matching other pipeline modules."""
        return self.remove_rain(bgr, check_first=True)


RainRemover = DirectionalRainRemover
