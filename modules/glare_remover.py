"""
glare_remover.py
================
pure-float32 Classical CV glare detection and hue-preserving
iterative gamma glare removal
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# Module-level discrete circle perimeter & ring neighbor caches (pickle-safe for class instances)
_CIRCLE_OFFSET_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_RING2_OFFSET_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

_SHIFTS_C_DY = np.array(
    [dy for dy in (-4, -2, 0, 2, 4) for _ in range(5)], dtype=np.int32
)[:, None]
_SHIFTS_C_DX = np.array(
    [dx for _ in range(5) for dx in (-4, -2, 0, 2, 4)], dtype=np.int32
)[:, None]
_SHIFTS_M_DY = np.array(
    [dy for dy in (-2, -1, 0, 1, 2) for _ in range(5)], dtype=np.int32
)[:, None]
_SHIFTS_M_DX = np.array(
    [dx for _ in range(5) for dx in (-2, -1, 0, 1, 2)], dtype=np.int32
)[:, None]
_SHIFTS_F_DY = np.array(
    [dy for dy in (-1, 0, 1) for _ in range(3)], dtype=np.int32
)[:, None]
_SHIFTS_F_DX = np.array(
    [dx for _ in range(3) for dx in (-1, 0, 1)], dtype=np.int32
)[:, None]


def _get_circle_boundary_offsets(
    r: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached exact cv2.circle boundary neighbor offsets (in_dy, in_dx, out_dy, out_dx)."""
    r_int = int(r)
    cached = _CIRCLE_OFFSET_CACHE.get(r_int)
    if cached is not None:
        return cached
    sz = 2 * r_int + 5
    c = r_int + 2
    mask = np.zeros((sz, sz), dtype=np.uint8)
    cv2.circle(mask, (c, c), r_int, 1, -1)
    ins = mask > 0
    hy, hx = np.where(ins[:, 1:] != ins[:, :-1])
    is_l = ins[hy, hx]
    vy, vx = np.where(ins[1:, :] != ins[:-1, :])
    is_t = ins[vy, vx]
    offsets = (
        np.concatenate([hy - c, np.where(is_t, vy, vy + 1) - c]).astype(np.int32),
        np.concatenate([np.where(is_l, hx, hx + 1) - c, vx - c]).astype(np.int32),
        np.concatenate([hy - c, np.where(is_t, vy + 1, vy) - c]).astype(np.int32),
        np.concatenate([np.where(is_l, hx + 1, hx) - c, vx - c]).astype(np.int32),
    )
    _CIRCLE_OFFSET_CACHE[r_int] = offsets
    return offsets


def _get_ring2_offsets(
    r: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached +/-1.5 px coarse ring neighbor offsets (in_dy, in_dx, out_dy, out_dx)."""
    r_int = int(r)
    cached = _RING2_OFFSET_CACHE.get(r_int)
    if cached is not None:
        return cached
    ang = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    rin = max(1.0, float(r_int) - 1.5)
    rout = float(r_int) + 1.5
    offsets = (
        np.round(rin * sa).astype(np.int32),
        np.round(rin * ca).astype(np.int32),
        np.round(rout * sa).astype(np.int32),
        np.round(rout * ca).astype(np.int32),
    )
    _RING2_OFFSET_CACHE[r_int] = offsets
    return offsets


class IterativeGammaGlareRemover:
    """Two-stage Classical CV glare detector and iterative gamma remover."""

    def __init__(
        self,
        # Core Iterative Gamma (Phase 2)
        gamma: float = 1.6,
        max_iters: int = 5,
        p92_anchor: float = 240.0,
        stop_p10: float = 85.0,
        stop_spread: float = 95.0,
        dark_guard_p50: float = 90.0,
        dark_guard_p92: float = 140.0,
        # Hue-Preserving Chroma Recovery (Phase 3)
        chroma_median_ksize: int = 3,
        chroma_gaussian_sigma: float = 0.8,
        chroma_gain_base: float = 1.0,
        chroma_gain_low_sat: float = 1.35,
        low_sat_chroma_thr: float = 35.0,
        # Phase 0 & Phase 1 Local Disc / Lobe Unblending
        despike_diff_min: float = 7.0,
        despike_pct_min: float = 70.0,
        despike_max_area: int = 11,
        post_despike_diff_min: float = 8.0,
        post_despike_pct_min: float = 75.0,
        post_despike_max_area: int = 9,
        gamma_toe: float = 0.04,
        alpha_bounds: Tuple[float, float] = (0.03, 0.85),
        max_blob_passes: int = 3,
        max_disc_passes: int = 8,
        radial_step_bounds: Tuple[float, float] = (5.5, 120.0),
        radial_min_pos_frac: float = 0.72,
        radial_sat_L_max: float = 246.0,
        radial_sky_clip_L: float = 252.0,
        radial_max_achrom_spread: float = 22.0,
        radial_min_channel_ratio: float = 0.45,
        radial_max_inner_sat: float = 65.0,
        centered_sign_max_inner_sat: float = 35.0,
        radial_channel_alpha_range: Tuple[float, float] = (0.70, 1.35),
        seam_diff_thr: float = 9.0,
        # Glare Detection (detect_glare) Thresholds
        dark_skip_D_max: float = 60.0,
        veil_d5_p5_min: float = 128.0,
        veil_p50_min: float = 180.0,
        veil_max_sat: float = 28.0,
        veil_max_std: float = 42.0,
        veil_d_p10_min: float = 100.0,
        veil_d_p50_min: float = 135.0,
        veil_hi_p95_min: float = 228.0,
        veil_hi_max_sat: float = 34.0,
        spec_p50_min: float = 190.0,
        spec_p95_min: float = 245.0,
        spec_d5_p90_min: float = 180.0,
        spec_max_std: float = 52.0,
        spec_max_sat: float = 50.0,
        lobe_step_bounds: Tuple[float, float] = (12.0, 65.0),
        lobe_max_achrom_spread: float = 18.0,
        lobe_max_inner_sat: float = 40.0,
        lobe_max_grad: float = 5.5,
        lobe_max_std: float = 16.0,
        lobe_min_solidity: float = 0.70,
        lobe_max_out_iqr: float = 55.0,
        det_radial_min_din: float = 65.0,
        det_radial_min_pos_sec: float = 0.78,
        det_radial_step_bounds: Tuple[float, float] = (9.0, 65.0),
        det_radial_max_spread: float = 16.0,
        det_radial_max_sat: float = 45.0,
        det_radial_max_in_std: float = 21.0,
        det_radial_max_out_iqr: float = 45.0,
        # Phase 3 Finishing & Optional Post-Glare Dark Recovery
        bilateral_d: int = 5,
        bilateral_sigma_color: float = 10.0,
        bilateral_sigma_space: float = 2.0,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: Tuple[int, int] = (1, 1),
        clahe_max_delta: float = 32.0,
        clahe_blend: float = 0.85,
        enable_post_dark_boost: bool = False,
        post_dark_med_thr: float = 68.0,
        post_dark_target_L: float = 110.0,
        enable_despike: bool = False,
        enable_phase3_post: bool = False,
    ) -> None:
        # Phase 2 Core Iterative Gamma
        self.gamma = float(gamma)
        self.max_iters = int(max_iters)
        self.p92_anchor = float(p92_anchor)
        self.stop_p10 = float(stop_p10)
        self.stop_spread = float(stop_spread)
        self.dark_guard_p50 = float(dark_guard_p50)
        self.dark_guard_p92 = float(dark_guard_p92)

        # Hue-Preserving Chroma Recovery
        self.chroma_median_ksize = int(chroma_median_ksize)
        self.chroma_gaussian_sigma = float(chroma_gaussian_sigma)
        self.chroma_gain_base = float(chroma_gain_base)
        self.chroma_gain_low_sat = float(chroma_gain_low_sat)
        self.low_sat_chroma_thr = float(low_sat_chroma_thr)

        # Phase 0 & Phase 1 Local Disc / Lobe Unblending
        self.despike_diff_min = float(despike_diff_min)
        self.despike_pct_min = float(despike_pct_min)
        self.despike_max_area = int(despike_max_area)
        self.post_despike_diff_min = float(post_despike_diff_min)
        self.post_despike_pct_min = float(post_despike_pct_min)
        self.post_despike_max_area = int(post_despike_max_area)
        self.gamma_toe = float(gamma_toe)
        self.alpha_bounds = (float(alpha_bounds[0]), float(alpha_bounds[1]))
        self.max_blob_passes = int(max_blob_passes)
        self.max_disc_passes = int(max_disc_passes)
        self.radial_step_bounds = (float(radial_step_bounds[0]), float(radial_step_bounds[1]))
        self.radial_min_pos_frac = float(radial_min_pos_frac)
        self.radial_sat_L_max = float(radial_sat_L_max)
        self.radial_sky_clip_L = float(radial_sky_clip_L)
        self.radial_max_achrom_spread = float(radial_max_achrom_spread)
        self.radial_min_channel_ratio = float(radial_min_channel_ratio)
        self.radial_max_inner_sat = float(radial_max_inner_sat)
        self.centered_sign_max_inner_sat = float(centered_sign_max_inner_sat)
        self.radial_channel_alpha_range = (
            float(radial_channel_alpha_range[0]),
            float(radial_channel_alpha_range[1]),
        )
        self.seam_diff_thr = float(seam_diff_thr)

        # Glare Detection Thresholds
        self.dark_skip_D_max = float(dark_skip_D_max)
        self.veil_d5_p5_min = float(veil_d5_p5_min)
        self.veil_p50_min = float(veil_p50_min)
        self.veil_max_sat = float(veil_max_sat)
        self.veil_max_std = float(veil_max_std)
        self.veil_d_p10_min = float(veil_d_p10_min)
        self.veil_d_p50_min = float(veil_d_p50_min)
        self.veil_hi_p95_min = float(veil_hi_p95_min)
        self.veil_hi_max_sat = float(veil_hi_max_sat)
        self.spec_p50_min = float(spec_p50_min)
        self.spec_p95_min = float(spec_p95_min)
        self.spec_d5_p90_min = float(spec_d5_p90_min)
        self.spec_max_std = float(spec_max_std)
        self.spec_max_sat = float(spec_max_sat)
        self.lobe_step_bounds = (float(lobe_step_bounds[0]), float(lobe_step_bounds[1]))
        self.lobe_max_achrom_spread = float(lobe_max_achrom_spread)
        self.lobe_max_inner_sat = float(lobe_max_inner_sat)
        self.lobe_max_grad = float(lobe_max_grad)
        self.lobe_max_std = float(lobe_max_std)
        self.lobe_min_solidity = float(lobe_min_solidity)
        self.lobe_max_out_iqr = float(lobe_max_out_iqr)
        self.det_radial_min_din = float(det_radial_min_din)
        self.det_radial_min_pos_sec = float(det_radial_min_pos_sec)
        self.det_radial_step_bounds = (float(det_radial_step_bounds[0]), float(det_radial_step_bounds[1]))
        self.det_radial_max_spread = float(det_radial_max_spread)
        self.det_radial_max_sat = float(det_radial_max_sat)
        self.det_radial_max_in_std = float(det_radial_max_in_std)
        self.det_radial_max_out_iqr = float(det_radial_max_out_iqr)

        # Phase 3 Finishing & Optional Post-Glare Dark Recovery
        self.bilateral_d = int(bilateral_d)
        self.bilateral_sigma_color = float(bilateral_sigma_color)
        self.bilateral_sigma_space = float(bilateral_sigma_space)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid = (int(clahe_tile_grid[0]), int(clahe_tile_grid[1]))
        self.clahe_max_delta = float(clahe_max_delta)
        self.clahe_blend = float(clahe_blend)
        self.enable_post_dark_boost = bool(enable_post_dark_boost)
        self.post_dark_med_thr = float(post_dark_med_thr)
        self.post_dark_target_L = float(post_dark_target_L)
        self.enable_despike = bool(enable_despike)
        self.enable_phase3_post = bool(enable_phase3_post)

    # ------------------------------------------------------------------ #
    # Internal Float32 Color-Space & Mathematical Primitives
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}.")

    @staticmethod
    def _to_lab_f32(img_f255: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert float32 [0, 255] BGR to float32 CIE LAB with L scaled to [0, 255]."""
        img01 = (np.clip(img_f255, 0.0, 255.0) / 255.0).astype(np.float32)
        lab = cv2.cvtColor(img01, cv2.COLOR_BGR2LAB)
        L = (lab[:, :, 0] * np.float32(2.55)).astype(np.float32)
        return L, lab[:, :, 1].astype(np.float32), lab[:, :, 2].astype(np.float32)

    @staticmethod
    def _to_hsv_s_f32(img_f255: np.ndarray) -> np.ndarray:
        """Extract float32 HSV Saturation scaled to [0, 255]."""
        img01 = (np.clip(img_f255, 0.0, 255.0) / 255.0).astype(np.float32)
        hsv = cv2.cvtColor(img01, cv2.COLOR_BGR2HSV)
        return (hsv[:, :, 1] * np.float32(255.0)).astype(np.float32)

    @staticmethod
    def _fill_interior_holes(mask: np.ndarray, max_hole_ratio: float = 0.30) -> np.ndarray:
        """Fill enclosed holes inside a blob mask without closing open boundaries."""
        h, w = mask.shape
        total = h * w
        filled = mask.copy()
        inv = (1 - filled).astype(np.uint8)
        n_inv, inv_lbls, inv_st, _ = cv2.connectedComponentsWithStats(inv)
        for hid in range(1, n_inv):
            x0, y0, bw, bh, area = inv_st[hid]
            touches_border = (x0 == 0) or (y0 == 0) or (x0 + bw >= w) or (y0 + bh >= h)
            if not touches_border and area < max_hole_ratio * total:
                filled[inv_lbls == hid] = 1
        return filled

    @staticmethod
    def _is_centered_clean_sign(
        cy: int,
        cx: int,
        r: float,
        L: np.ndarray,
        inside: np.ndarray,
        med_sout: float,
        S: Optional[np.ndarray] = None,
        max_inner_sat: float = 35.0,
    ) -> bool:
        """Reject circular traffic sign borders naturally centered in the crop."""
        h, w = L.shape
        min_dim = float(min(h, w))
        dist_to_ctr = float(np.hypot(cy - h / 2.0, cx - w / 2.0)) / max(min_dim, 1.0)
        is_sign_geo = (dist_to_ctr < 0.18) and (0.20 * min_dim <= r <= 0.50 * min_dim)
        if not is_sign_geo:
            return False
        if S is not None and float(np.median(S[inside])) > max_inner_sat:
            return True
        sout_thr = 40.0 if r < 0.30 * min_dim else 70.0
        return (float(L[inside].std()) > 22.0) or (med_sout > sout_thr)

    def _smooth_veil_gamma_unblend_f32(
        self, vals: np.ndarray, alpha_est: float
    ) -> np.ndarray:
        """
        C^1-continuous Smooth-Toe Power-Law Veil Unblending in pure float32:
          - For u >= alpha + toe: exact physical unblend (u - alpha) / (1 - alpha)
          - For u <  alpha + toe: C^1-matched power-law gamma toe (u / u0)^p * y0
            with p = 1 + alpha / toe so dark shadows never hard-clip to black.
        """
        a_lo, a_hi = self.alpha_bounds
        a = float(np.clip(alpha_est, a_lo, a_hi))
        toe = self.gamma_toe
        u = np.clip(vals.astype(np.float32), 0.0, 255.0) / np.float32(255.0)
        u0 = a + toe
        y0 = toe / (1.0 - a)
        p = float(np.clip(u0 / max(toe, 1e-4), 1.2, 8.0))
        u_lin = (u - a) / (1.0 - a)
        u_toe = y0 * (np.clip(u / max(u0, 1e-4), 0.0, 1.0) ** p)
        return (np.clip(np.where(u >= u0, u_lin, u_toe), 0.0, 1.0) * np.float32(255.0)).astype(np.float32)

    def _apply_dark_gamma_boost_f32(self, L_f: np.ndarray) -> np.ndarray:
        """Apply adaptive inverse-gamma (gamma < 1) to recover revealed low-light signs."""
        L_c = np.clip(L_f.astype(np.float32), 0.0, 255.0)
        med = float(np.median(L_c))
        if med >= self.post_dark_med_thr:
            return L_c
        med_safe = max(med, 8.0)
        g_low = float(
            np.clip(
                np.log(self.post_dark_target_L / 255.0) / np.log(med_safe / 255.0),
                0.38,
                0.85,
            )
        )
        return (
            np.float32(255.0) * ((L_c / np.float32(255.0)) ** np.float32(g_low))
        ).astype(np.float32)

    def _prepare_chroma_f32(
        self, a_f: np.ndarray, b_f: np.ndarray, s_p90_p1: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Denoise Phase-1 LAB chroma (a, b) in float32 and gently boost veiled chroma."""
        a_sm = a_f.astype(np.float32)
        b_sm = b_f.astype(np.float32)
        k = int(self.chroma_median_ksize)
        if k == 3:
            a_sm = cv2.medianBlur(a_sm, 3)
            b_sm = cv2.medianBlur(b_sm, 3)
        elif k >= 5 and k % 2 == 1:
            # OpenCV medianBlur on CV_32F only supports ksize <= 3; shift-round safely for larger odd k
            a_sm = (
                cv2.medianBlur(np.clip(a_sm + np.float32(128.0), 0.0, 255.0).astype(np.uint8), k).astype(
                    np.float32
                )
                - np.float32(128.0)
            )
            b_sm = (
                cv2.medianBlur(np.clip(b_sm + np.float32(128.0), 0.0, 255.0).astype(np.uint8), k).astype(
                    np.float32
                )
                - np.float32(128.0)
            )
        if self.chroma_gaussian_sigma > 0.0:
            a_sm = cv2.GaussianBlur(a_sm.astype(np.float32), (3, 3), self.chroma_gaussian_sigma)
            b_sm = cv2.GaussianBlur(b_sm.astype(np.float32), (3, 3), self.chroma_gaussian_sigma)
        w_low = float(
            np.clip(
                (self.low_sat_chroma_thr - s_p90_p1) / max(self.low_sat_chroma_thr, 1e-3),
                0.0,
                1.0,
            )
        )
        scale = np.float32(
            self.chroma_gain_base + (self.chroma_gain_low_sat - self.chroma_gain_base) * w_low
        )
        return (a_sm * scale).astype(np.float32), (b_sm * scale).astype(np.float32)

    def _despike_compact_f32(
        self,
        img_f: np.ndarray,
        diff_min: float,
        pct_min: float,
        max_area: int,
    ) -> np.ndarray:
        """
        Phase 0: Suppress only compact bright outlier spikes while protecting both
        extended sign edges and unblended plateau corners/tips.
        """
        h, w = img_f.shape[:2]
        L, _, _ = self._to_lab_f32(img_f)
        m5_L = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 5).astype(np.float32)
        pct_thr = min(float(np.percentile(L, float(pct_min))), 185.0)
        spike_raw = (L - m5_L > float(diff_min)) & (L >= pct_thr)
        if not spike_raw.any():
            return img_f
        # Plateau corners/tips sit directly adjacent to equal/brighter non-spike interior pixels;
        # isolated specular spikes sit strictly above every adjacent non-spike pixel.
        non_spike_L = np.where(~spike_raw, L, np.float32(-1e4)).astype(np.float32)
        max_plateau_nbr = cv2.dilate(non_spike_L, np.ones((3, 3), dtype=np.uint8))
        spike_cand = spike_raw & (L > (max_plateau_nbr + np.float32(3.0)))
        if not spike_cand.any():
            return img_f
        n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(
            spike_cand.astype(np.uint8), connectivity=8
        )
        mask = np.zeros((h, w), dtype=bool)
        max_a = int(max_area)
        for sid in range(1, n_sp):
            if int(sp_st[sid, cv2.CC_STAT_AREA]) <= max_a:
                mask |= sp_lbl == sid
        if not mask.any():
            return img_f
        out = img_f.copy()
        u8 = np.clip(img_f, 0, 255).astype(np.uint8)
        for ch in range(3):
            out[:, :, ch] = np.where(
                mask,
                cv2.medianBlur(u8[:, :, ch], 5).astype(np.float32),
                out[:, :, ch],
            )
        return out

    # ------------------------------------------------------------------ #
    # Geometry & Glare-Candidate Discovery Helpers
    # ------------------------------------------------------------------ #
    def _find_achromatic_arc_centers_f32(
        self, img_f: np.ndarray, top_k: int = 4
    ) -> List[Tuple[int, int]]:
        """
        Discover circle/arc glare centers (including off-border centers) via
        gradient-normal voting strictly on aligned achromatic edges.
        """
        img_f = img_f.astype(np.float32)
        h, w = img_f.shape[:2]
        min_dim = min(h, w)
        D = img_f.min(axis=2)

        gx_ch = [cv2.Sobel(img_f[:, :, c], cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0) for c in range(3)]
        gy_ch = [cv2.Sobel(img_f[:, :, c], cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0) for c in range(3)]
        g_ch = [np.hypot(gx_ch[c], gy_ch[c]) for c in range(3)]

        gray = img_f.mean(axis=2).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0)
        mag = np.hypot(gx, gy)

        achrom = (
            (gx_ch[0] * gx_ch[2] + gy_ch[0] * gy_ch[2] > 0)
            & (gx_ch[0] * gx_ch[1] + gy_ch[0] * gy_ch[1] > 0)
            & (np.abs(g_ch[2] - g_ch[0]) <= 0.25 * mag + 2.0)
            & (np.abs(g_ch[1] - g_ch[0]) <= 0.25 * mag + 2.0)
            & (mag >= 3.5)
            & (mag <= 42.0)
            & (D >= 55.0)
        )
        ey, ex = np.where(achrom)
        if len(ey) < 12:
            return []

        pad = int(0.85 * max(h, w))
        acc = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float32)
        nx = gx[ey, ex] / (mag[ey, ex] + 1e-6)
        ny = gy[ey, ex] / (mag[ey, ex] + 1e-6)
        wts = np.minimum(mag[ey, ex], 18.0)

        r_min = max(5, int(0.15 * min_dim))
        r_max = int(1.45 * max(h, w))
        if r_min >= r_max:
            return []
        rs = np.arange(r_min, r_max, 2, dtype=np.float32)[:, None]
        vx = np.round(ex[None, :] + rs * nx[None, :]).astype(np.int32) + pad
        vy = np.round(ey[None, :] + rs * ny[None, :]).astype(np.int32) + pad
        valid = (vx >= 0) & (vx < w + 2 * pad) & (vy >= 0) & (vy < h + 2 * pad)
        for ri in range(len(rs)):
            m = valid[ri]
            np.add.at(acc, (vy[ri, m], vx[ri, m]), wts[m] / (rs[ri, 0] ** 0.35))

        acc_sm = cv2.GaussianBlur(acc, (5, 5), 1.3)
        cands: List[Tuple[int, int]] = []
        acc_work = acc_sm.copy()
        for _ in range(top_k + 4):
            idx = int(np.argmax(acc_work))
            py, px = divmod(idx, acc_work.shape[1])
            if float(acc_work[py, px]) < 9.0:
                break
            cy, cx = py - pad, px - pad
            cv2.circle(acc_work, (px, py), 5, 0.0, -1)
            if any(np.hypot(cy - y0, cx - x0) <= 4.0 for y0, x0 in cands):
                continue
            cands.append((cy, cx))
            if len(cands) >= top_k:
                break
        return cands

    # ------------------------------------------------------------------ #
    # Public Method 1: Glare Detection (Checks If Treatment Is Needed)
    # ------------------------------------------------------------------ #
    def detect_glare(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Check whether an image suffers from glares/veiling washout requiring treatment.

        Uses three physical, zero-overfitting Classical CV cues in pure float32:
          1. Dark-Channel Global Veil / Specular Washout (5x5 eroded min(R,G,B))
          2. Localized Achromatic Glare Lobe (contrast-compressed flat core + shadow guard)
          3. Monotonic Radial Glare Convergence (gradient-normal ray voting + sector check)

        Returns:
          (needs_glare_removal, info_dict)
        """
        self._validate_bgr(bgr)
        img = bgr.astype(np.float32)
        h, w = img.shape[:2]
        total, min_dim = h * w, min(h, w)

        L, _, _ = self._to_lab_f32(img)
        S = self._to_hsv_s_f32(img)
        D = img.min(axis=2)
        C = img.max(axis=2) - D

        base_info: Dict[str, Any] = {
            "cue": "NONE",
            "centers": [],
            "l_med": float(np.median(L)),
            "l_std": float(L.std()),
            "s_mean": float(S.mean()),
            "d5_p5": 0.0,
        }

        if float(D.max()) < self.dark_skip_D_max:
            base_info["cue"] = "TOO_DARK"
            return False, base_info

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_veil = k5 if min_dim >= 42 else k3
        Dv = cv2.erode(D.astype(np.float32), k_veil)

        dv_p5, dv_p10, dv_p50, dv_p90 = np.percentile(Dv, [5, 10, 50, 90])
        _, l_p50, l_p95 = np.percentile(L, [5, 50, 95])
        l_std = float(L.std())
        s_mean = float(S.mean())
        base_info["d5_p5"] = float(dv_p5)

        # Cue 1: Global Dark-Channel Veiling Glare / Specular Washout
        if (
            dv_p5 >= self.veil_d5_p5_min
            and l_p50 >= self.veil_p50_min
            and s_mean <= self.veil_max_sat
            and l_std <= self.veil_max_std
        ) or (
            dv_p10 >= self.veil_d_p10_min
            and dv_p50 >= self.veil_d_p50_min
            and l_p50 >= self.veil_p50_min
            and l_p95 >= self.veil_hi_p95_min
            and s_mean <= self.veil_hi_max_sat
            and l_std <= self.veil_max_std
        ):
            base_info["cue"] = "GLOBAL_VEIL"
            return True, base_info

        if (
            l_p50 >= self.spec_p50_min
            and l_p95 >= self.spec_p95_min
            and dv_p90 >= self.spec_d5_p90_min
            and l_std <= self.spec_max_std
            and s_mean <= self.spec_max_sat
        ):
            base_info["cue"] = "SPECULAR_WASH"
            return True, base_info

        # Cue 2: Localized Achromatic Glare Lobe (catches sharp & smooth lobes)
        gx_L = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0)
        gy_L = cv2.Sobel(L.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0)
        grad_L = np.hypot(gx_L, gy_L)
        d_p10, d_p95 = float(np.percentile(D, 10)), float(np.percentile(D, 95))
        k_open = k5 if min_dim >= 42 else k3
        eff_min = max(25, int(0.065 * total))

        for frac in (0.10, 0.20, 0.32):
            thr = max(70.0, d_p95 - max(10.0, frac * (d_p95 - d_p10)))
            raw = ((D >= thr) & (C <= 34.0)).astype(np.uint8)
            opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
            n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(opened)
            for bid in range(1, n_cc):
                area = int(st[bid, cv2.CC_STAT_AREA])
                if not (eff_min <= area < int(0.85 * total)):
                    continue
                blob = (lbls == bid).astype(np.uint8)
                inside = blob > 0
                core = cv2.erode(blob, k3, iterations=1) > 0
                if core.sum() < 12:
                    core = inside
                in_rim = inside & (~core)
                if in_rim.sum() < 6:
                    in_rim = inside

                out_rim = (cv2.dilate(blob, k3, iterations=4) > 0) & (
                    cv2.dilate(blob, k3, iterations=1) == 0
                )
                if out_rim.sum() < 8:
                    out_rim = (cv2.dilate(blob, k3, iterations=2) > 0) & (~inside)
                if out_rim.sum() < 8:
                    continue

                out_L = L[out_rim]
                out_p25, out_p75 = np.percentile(out_L, [25, 75])
                if (float(np.median(L[inside])) - float(out_p75)) < 8.0:
                    continue
                if float(out_p75 - out_p25) > self.lobe_max_out_iqr:
                    continue
                if float(np.median(D[core])) < float(np.median(D[in_rim])) - 2.0:
                    continue

                in_bgr = np.median(img[inside], axis=0)
                out_bgr = np.median(img[out_rim], axis=0)
                steps = in_bgr - out_bgr
                min_step = float(steps.min())
                achrom_spread = float(steps.max() - steps.min())
                s_in = float(np.median(S[inside]))
                s_out = float(np.median(S[out_rim]))
                in_grad_med = float(np.median(grad_L[core]))
                in_std = float(L[core].std())

                cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                hull_area = cv2.contourArea(cv2.convexHull(cnts[0])) if cnts else float(area)
                solidity = float(area) / max(hull_area, 1.0)

                touches_cnt = sum(
                    [
                        bool(blob[0, :].any()),
                        bool(blob[-1, :].any()),
                        bool(blob[:, 0].any()),
                        bool(blob[:, -1].any()),
                    ]
                )
                if touches_cnt >= 3 and area > int(0.35 * total) and in_std < 3.0:
                    continue

                step_lo, step_hi = self.lobe_step_bounds
                if (
                    step_lo <= min_step <= step_hi
                    and achrom_spread <= self.lobe_max_achrom_spread
                    and s_in <= self.lobe_max_inner_sat
                    and s_in <= s_out + 10.0
                    and in_grad_med <= self.lobe_max_grad
                    and in_std <= self.lobe_max_std
                    and solidity >= self.lobe_min_solidity
                ):
                    ys_b, xs_b = np.where(inside)
                    cy_b = int(round(float(ys_b.mean())))
                    cx_b = int(round(float(xs_b.mean())))
                    base_info.update(
                        {
                            "cue": "ACHROM_LOBE",
                            "centers": [(cy_b, cx_b)],
                            "step": round(min_step, 1),
                            "area": area,
                        }
                    )
                    return True, base_info

        # Cue 3: Monotonic Radial Glare Convergence (catches off-border & partial flares)
        cands = self._find_achromatic_arc_centers_f32(img, top_k=4)
        Y_g, X_g = np.ogrid[:h, :w]
        min_r_phys = max(7, int(0.18 * min_dim))
        r_max = int(1.45 * max(h, w))
        for cy, cx in cands:
            dist_f = np.sqrt((Y_g - cy) ** 2 + (X_g - cx) ** 2)
            dist = np.round(dist_f).astype(np.int32)
            rm = min(int(dist.max()) + 1, r_max)
            if min_r_phys >= rm - 2:
                continue

            d_flat = dist.ravel()
            m_ok = d_flat < rm
            cnt = np.bincount(d_flat[m_ok], minlength=rm).astype(np.float32)
            d_sum = np.bincount(
                d_flat[m_ok], weights=D.ravel()[m_ok], minlength=rm
            ).astype(np.float32)
            mean_D = np.where(cnt >= 8, d_sum / np.maximum(cnt, 1.0), -1.0)

            cand_rs: List[Tuple[float, int]] = []
            for r in range(min_r_phys, rm - 2):
                if cnt[r] < 10 or mean_D[r - 2] < 0 or mean_D[r + 2] < 0:
                    continue
                drop = float(mean_D[r - 2] - mean_D[r + 2])
                if drop >= self.det_radial_step_bounds[0]:
                    cand_rs.append((drop, r))
            cand_rs.sort(reverse=True)

            for _, r in cand_rs[:3]:
                in_ring = (dist_f >= max(2.0, r - 2.5)) & (dist_f <= r - 0.5)
                out_ring = (dist_f >= r + 1.5) & (dist_f <= r + 3.5)
                inside = dist_f <= r
                area_in = int(inside.sum())
                if area_in < max(40, int(0.06 * total)) or area_in > int(0.92 * total):
                    continue
                if in_ring.sum() < 12 or out_ring.sum() < 12:
                    continue

                inner_core = dist_f <= (0.55 * r)
                if inner_core.sum() >= 8:
                    if float(np.median(D[inner_core])) < float(np.median(D[in_ring])) - 3.0:
                        continue
                    if float(L[inner_core].std()) > self.lobe_max_std:
                        continue

                if float(L[inside].std()) > self.det_radial_max_in_std:
                    continue
                out_p25, out_p75 = np.percentile(L[out_ring], [25, 75])
                if float(np.median(L[in_ring])) - float(out_p75) < 6.0:
                    continue
                if float(out_p75 - out_p25) > self.det_radial_max_out_iqr:
                    continue
                if self._is_centered_clean_sign(
                    cy,
                    cx,
                    float(r),
                    L,
                    inside,
                    float(np.median(S[out_ring])),
                    S=S,
                    max_inner_sat=self.centered_sign_max_inner_sat,
                ):
                    continue

                ang = np.arctan2(Y_g - cy, X_g - cx)
                sec_steps, sec_spreads, sec_sin, sec_sout, sec_din = [], [], [], [], []
                for k_s in range(12):
                    a0 = -np.pi + k_s * (2.0 * np.pi / 12.0)
                    sm = (ang >= a0) & (ang < a0 + (2.0 * np.pi / 12.0))
                    ir_s, or_s = in_ring & sm, out_ring & sm
                    if ir_s.sum() >= 2 and or_s.sum() >= 2:
                        ib = np.median(img[ir_s], axis=0)
                        ob = np.median(img[or_s], axis=0)
                        st_s = ib - ob
                        sec_steps.append(float(st_s.min()))
                        sec_spreads.append(float(st_s.max() - st_s.min()))
                        sec_sin.append(float(np.median(S[ir_s])))
                        sec_sout.append(float(np.median(S[or_s])))
                        sec_din.append(float(np.median(D[ir_s])))
                if len(sec_steps) < 4 or (len(sec_steps) == 4 and area_in < int(0.20 * total)):
                    continue

                med_step = float(np.median(sec_steps))
                r_lo, r_hi = self.det_radial_step_bounds
                if (
                    float(np.median(sec_din)) >= self.det_radial_min_din
                    and float(np.mean([x >= 6.0 for x in sec_steps])) >= self.det_radial_min_pos_sec
                    and r_lo <= med_step <= r_hi
                    and float(np.median(sec_spreads)) <= self.det_radial_max_spread
                    and float(np.median(sec_sin)) <= self.det_radial_max_sat
                    and float(np.median(sec_sin)) <= float(np.median(sec_sout)) + 10.0
                ):
                    base_info.update(
                        {"cue": "RADIAL_GLARE", "centers": [(cy, cx)], "r": r, "step": round(med_step, 1)}
                    )
                    return True, base_info

        base_info["cue"] = "CLEAN_OR_OTHER"
        return False, base_info

    # ------------------------------------------------------------------ #
    # Phase 1A & 1B Helpers: Localized Smooth-Toe Glare Unblending
    # ------------------------------------------------------------------ #
    def _find_glare_seeds_f32(
        self, img_f: np.ndarray, L: np.ndarray, S: np.ndarray
    ) -> List[Tuple[int, int]]:
        """
        Multi-source disc center discovery combining:
          A) Bright-side achromatic gradient-normal voting (sublinear edge weights),
          B) Dark-Channel high-pass centroids, and
          C) Low-saturation Difference-of-Gaussians bright-blob local maxima.
        """
        h, w = img_f.shape[:2]
        min_dim = min(h, w)
        ctrs: List[Tuple[int, int]] = []
        img32 = img_f.astype(np.float32)
        L32 = L.astype(np.float32)
        S32 = S.astype(np.float32)
        D = img32.min(axis=2)

        # Source A: Bright-side achromatic gradient-normal voting
        gx_ch = [
            cv2.Sobel(img32[:, :, c], cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0)
            for c in range(3)
        ]
        gy_ch = [
            cv2.Sobel(img32[:, :, c], cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0)
            for c in range(3)
        ]
        g_ch = [np.hypot(gx_ch[c], gy_ch[c]) for c in range(3)]
        gray = img32.mean(axis=2).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / np.float32(8.0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / np.float32(8.0)
        mag = np.hypot(gx, gy)
        k3 = np.ones((3, 3), dtype=np.uint8)
        D_hi = cv2.dilate(D, k3)
        S_lo = cv2.erode(S32, k3)
        achrom = (
            (gx_ch[0] * gx_ch[2] + gy_ch[0] * gy_ch[2] > 0)
            & (gx_ch[0] * gx_ch[1] + gy_ch[0] * gy_ch[1] > 0)
            & (np.abs(g_ch[2] - g_ch[0]) <= 0.32 * mag + 2.8)
            & (np.abs(g_ch[1] - g_ch[0]) <= 0.32 * mag + 2.8)
            & (mag >= 2.5)
            & (mag <= 55.0)
            & (D_hi >= 60.0)
            & (S_lo <= 55.0)
        )
        ey, ex = np.where(achrom)
        if len(ey) >= 10:
            pad = int(0.85 * max(h, w))
            acc = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float32)
            nx = gx[ey, ex] / (mag[ey, ex] + 1e-6)
            ny = gy[ey, ex] / (mag[ey, ex] + 1e-6)
            wts = (np.minimum(mag[ey, ex], 12.0) ** 0.6).astype(np.float32)
            r_min = max(6, int(0.14 * min_dim))
            r_max = int(1.45 * max(h, w))
            if r_min < r_max:
                rs = np.arange(r_min, r_max, 2, dtype=np.float32)[:, None]
                vx = np.round(ex[None, :] + rs * nx[None, :]).astype(np.int32) + pad
                vy = np.round(ey[None, :] + rs * ny[None, :]).astype(np.int32) + pad
                valid = (vx >= 0) & (vx < w + 2 * pad) & (vy >= 0) & (vy < h + 2 * pad)
                for ri in range(len(rs)):
                    m = valid[ri]
                    np.add.at(acc, (vy[ri, m], vx[ri, m]), wts[m] / (rs[ri, 0] ** np.float32(0.40)))
            acc_work = cv2.GaussianBlur(acc, (5, 5), 1.1)
            for _ in range(10):
                idx = int(np.argmax(acc_work))
                py, px = divmod(idx, acc_work.shape[1])
                if float(acc_work[py, px]) < 5.0:
                    break
                cy, cx = py - pad, px - pad
                cv2.circle(acc_work, (px, py), 5, 0.0, -1)
                if all(np.hypot(cy - y0, cx - x0) > 3.5 for y0, x0 in ctrs):
                    ctrs.append((cy, cx))
                if len(ctrs) >= 6:
                    break

        # Source B: Dark-Channel high-pass centroids sorted by component area descending
        D_blur = cv2.GaussianBlur(D, (0, 0), max(4.0, 0.25 * min_dim))
        hp_D = D - D_blur
        C = img32.max(axis=2) - D
        k3e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        b_cands: List[Tuple[int, int, int]] = []
        for pct in (82, 70):
            thr = float(np.percentile(hp_D, pct))
            if thr < 3.0:
                continue
            raw = ((hp_D >= thr) & (D >= 80.0) & (C <= 45.0)).astype(np.uint8)
            op = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k3e)
            n_cc, _, st, cents = cv2.connectedComponentsWithStats(op)
            for bid in range(1, n_cc):
                area = int(st[bid, cv2.CC_STAT_AREA])
                if area >= 24:
                    b_cands.append((area, int(round(cents[bid][1])), int(round(cents[bid][0]))))
        b_cands.sort(reverse=True)
        added_b = 0
        for _, cy_b, cx_b in b_cands:
            if all(np.hypot(cy_b - y0, cx_b - x0) > 3.5 for y0, x0 in ctrs):
                ctrs.append((cy_b, cx_b))
                added_b += 1
                if added_b >= 5:
                    break

        # Source C: Low-saturation DoG bright-blob local maxima (catches compact bokeh ghosts)
        dog = cv2.GaussianBlur(L32, (5, 5), 1.6) - cv2.GaussianBlur(
            L32, (0, 0), max(5.0, 0.22 * min_dim)
        )
        dog_work = np.where(
            (L32 >= 90.0) & (L32 < self.radial_sat_L_max) & (S32 <= 35.0),
            dog,
            np.float32(-1e4),
        ).astype(np.float32)
        added_c = 0
        for _ in range(6):
            idx = int(np.argmax(dog_work))
            py, px = divmod(idx, w)
            if float(dog_work[py, px]) < 6.0:
                break
            cv2.circle(dog_work, (px, py), max(5, int(0.14 * min_dim)), -1e4, -1)
            if all(np.hypot(py - y0, px - x0) > 3.5 for y0, x0 in ctrs):
                ctrs.append((py, px))
                added_c += 1
                if added_c >= 4:
                    break

        return ctrs

    @staticmethod
    def _make_padded_L_f32(L: np.ndarray) -> Tuple[np.ndarray, int]:
        """Pad L once per pass with -1e4 sentinel to avoid repeated bounds clipping."""
        h, w = L.shape
        pad = int(2.35 * max(h, w)) + 20
        L_pad = np.full((h + 2 * pad, w + 2 * pad), -1e4, dtype=np.float32)
        L_pad[pad : pad + h, pad : pad + w] = L
        return L_pad, pad

    @staticmethod
    def _make_padded_LC_f32(
        L: np.ndarray, img_f: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Pad L (sentinel -1e4) and BGR img_f (zeros) once per pass."""
        h, w = L.shape
        L_pad, pad = IterativeGammaGlareRemover._make_padded_L_f32(L)
        C_pad = np.zeros((h + 2 * pad, w + 2 * pad, 3), dtype=np.float32)
        C_pad[pad : pad + h, pad : pad + w] = img_f
        return L_pad, C_pad, pad

    def _score_coarse_ring2_f32(
        self,
        L_pad: np.ndarray,
        C_pad: np.ndarray,
        pad: int,
        cy0: int,
        cx0: int,
        r: int,
    ) -> Optional[Tuple[float, int, int, int]]:
        """Vectorized 5x5 coarse shift scoring with lazy 3-channel achromatic step & uniformity."""
        in_dy, in_dx, out_dy, out_dx = _get_ring2_offsets(r)
        cy_p, cx_p = cy0 + pad, cx0 + pad
        iy = cy_p + _SHIFTS_C_DY + in_dy[None, :]
        ix = cx_p + _SHIFTS_C_DX + in_dx[None, :]
        oy = cy_p + _SHIFTS_C_DY + out_dy[None, :]
        ox = cx_p + _SHIFTS_C_DX + out_dx[None, :]
        lin = L_pad[iy, ix]
        lout = L_pad[oy, ox]
        ok = (lin > -1e3) & (lout > -1e3)
        u = ok & (lout < self.radial_sat_L_max)
        cnt = u.sum(axis=1)
        if int(cnt.max()) < 6:
            return None
        diff_L = lin - lout
        u_pos = u & (diff_L > 2.5)
        pos_cnt = u_pos.sum(axis=1)
        pf = pos_cnt / np.maximum(cnt, 1)
        if float(pf.max()) < 0.52:
            return None
        ok_cnt = ok.sum(axis=1)
        in_sat_frac = (ok & (lin >= self.radial_sky_clip_L)).sum(axis=1) / np.maximum(ok_cnt, 1)
        cand = (cnt >= 6) & (pos_cnt >= 4) & (in_sat_frac <= 0.75) & (pf >= 0.52)
        if not cand.any():
            return None
        vi = np.where(cand)[0]
        u_v = u[vi]
        up_v = u_pos[vi]
        cnt_v = cnt[vi]
        pcnt_v = pos_cnt[vi]
        dL_cap = np.clip(diff_L[vi], -15.0, 55.0)
        mean_L = (dL_cap * u_v).sum(axis=1) / cnt_v
        ok_m = mean_L >= 3.0
        if not ok_m.any():
            return None
        vi = vi[ok_m]
        up_v = up_v[ok_m]
        cnt_v = cnt_v[ok_m]
        pcnt_v = pcnt_v[ok_m]
        dL_cap = dL_cap[ok_m]
        mean_Lp = (dL_cap * up_v).sum(axis=1) / pcnt_v
        var_Lp = (((dL_cap - mean_Lp[:, None]) ** 2) * up_v).sum(axis=1) / pcnt_v
        std_Lp = np.sqrt(np.maximum(var_Lp, 0.0))
        diff_c = np.clip(C_pad[iy[vi], ix[vi]] - C_pad[oy[vi], ox[vi]], -15.0, 55.0)
        mc_pos = (diff_c * up_v[:, :, None]).sum(axis=1) / pcnt_v[:, None]
        min_cp = mc_pos.min(axis=1)
        max_cp = mc_pos.max(axis=1)
        crat = min_cp / np.maximum(max_cp, 1e-3)
        unif = 1.0 / (1.0 + 0.5 * std_Lp / np.maximum(mean_Lp, 8.0))
        sc = np.where(
            (min_cp >= 4.0) & (crat >= 0.44),
            min_cp * (pf[vi] ** 2.4) * unif * np.minimum(1.0, cnt_v / 8.0),
            -1.0,
        )
        bi_sub = int(np.argmax(sc))
        if float(sc[bi_sub]) <= 0.0:
            return None
        bi = int(vi[bi_sub])
        return float(sc[bi_sub]), int(cy0 + _SHIFTS_C_DY[bi, 0]), int(cx0 + _SHIFTS_C_DX[bi, 0]), int(r)

    def _score_fine_shifts_f32(
        self,
        L_pad: np.ndarray,
        pad: int,
        h: int,
        w: int,
        cy1: int,
        cx1: int,
        r: int,
        wide: bool = False,
        is_concentric: bool = False,
    ) -> Optional[Tuple[float, int, int, int]]:
        """Vectorized exact-perimeter shift evaluation with unsaturated-sky & inversion guards."""
        sdy, sdx = (_SHIFTS_M_DY, _SHIFTS_M_DX) if wide else (_SHIFTS_F_DY, _SHIFTS_F_DX)
        in_dy, in_dx, out_dy, out_dx = _get_circle_boundary_offsets(r)
        cy_p, cx_p = cy1 + pad, cx1 + pad
        lin = L_pad[cy_p + sdy + in_dy[None, :], cx_p + sdx + in_dx[None, :]]
        lout = L_pad[cy_p + sdy + out_dy[None, :], cx_p + sdx + out_dx[None, :]]
        ok = (lin > -1e3) & (lout > -1e3)
        ok_cnt = ok.sum(axis=1)
        min_ok = 8 if is_concentric else 16
        min_u = 6 if is_concentric else 10
        if int(ok_cnt.max()) < min_ok:
            return None
        u = ok & (lout < self.radial_sat_L_max)
        u_cnt = u.sum(axis=1)
        if int(u_cnt.max()) < min_u:
            return None
        diff = lin - lout
        pf = (u & (diff > 2.5)).sum(axis=1) / np.maximum(u_cnt, 1)
        if float(pf.max()) < 0.58:
            return None
        sat = ok & (~u)
        sat_cnt = sat.sum(axis=1)
        sat_bad = (
            (sat_cnt >= 10)
            & (sat_cnt >= 0.12 * ok_cnt)
            & ((sat & (lin < lout - 5.0)).sum(axis=1) > 0.25 * np.maximum(sat_cnt, 1))
        )
        nf = (u & (diff < -3.5)).sum(axis=1) / np.maximum(u_cnt, 1)
        if is_concentric:
            pf_ok = np.where(
                ok_cnt < 16,
                pf >= 0.88,
                (pf >= 0.65)
                | ((pf >= 0.58) & (nf <= 0.20) & (r <= max(11, int(0.28 * min(h, w))))),
            )
        else:
            pf_ok = (pf >= 0.65) | (
                (pf >= 0.58) & (nf <= 0.20) & (r <= max(11, int(0.28 * min(h, w))))
            )
        valid_row = (ok_cnt >= min_ok) & (u_cnt >= min_u) & (~sat_bad) & pf_ok
        if not valid_row.any():
            return None
        v_idx = np.where(valid_row)[0]
        if len(v_idx) > 3:
            approx_d = np.where(u[v_idx], np.clip(diff[v_idx], -15.0, 120.0), 0.0).sum(
                axis=1
            ) / np.maximum(u_cnt[v_idx], 1)
            approx_sc = approx_d * (pf[v_idx] ** 2.2) * np.minimum(1.0, u_cnt[v_idx] / 28.0)
            v_idx = v_idx[np.argpartition(approx_sc, -3)[-3:]]
        best: Optional[Tuple[float, int, int, int]] = None
        for ri in v_idx:
            med_dL = float(np.median(diff[ri, u[ri]]))
            if med_dL < (10.0 if (is_concentric and ok_cnt[ri] < 16) else 4.5):
                continue
            sc = med_dL * (float(pf[ri]) ** 2.2) * min(1.0, float(u_cnt[ri]) / 28.0)
            if best is None or sc > best[0]:
                best = (sc, int(cy1 + sdy[ri, 0]), int(cx1 + sdx[ri, 0]), int(r))
        return best

    def _snap_circle_exact_f32(
        self,
        L_pad: np.ndarray,
        pad: int,
        h: int,
        w: int,
        cy: int,
        cx: int,
        r: int,
        min_r: int,
        max_r: int,
    ) -> Optional[Tuple[float, int, int, int]]:
        """Two-step wide +/-2 vectorized recenter followed by +/-1 hill-climb convergence."""
        best: Optional[Tuple[float, int, int, int]] = None
        cy_cur, cx_cur, r_cur = int(cy), int(cx), int(r)
        for _ in range(2):
            improved = False
            for dr in (-2, -1, 0, 1, 2):
                rr = r_cur + dr
                if min_r <= rr <= max_r:
                    ev = self._score_fine_shifts_f32(L_pad, pad, h, w, cy_cur, cx_cur, rr, wide=True)
                    if ev is not None and (best is None or ev[0] > best[0] + 1e-4):
                        best = ev
                        improved = True
            if not improved or best is None or best[0] < 10.0:
                break
            if (
                abs(best[1] - cy_cur) == 2
                or abs(best[2] - cx_cur) == 2
                or abs(best[3] - r_cur) == 2
            ):
                cy_cur, cx_cur, r_cur = best[1], best[2], best[3]
            else:
                break
        if best is None:
            return None
        for _ in range(3):
            _, cy0, cx0, r0 = best
            improved = False
            for dr in (-1, 0, 1):
                rr = r0 + dr
                if min_r <= rr <= max_r:
                    ev = self._score_fine_shifts_f32(L_pad, pad, h, w, cy0, cx0, rr, wide=False)
                    if ev is not None and ev[0] > best[0] + 1e-4:
                        best = ev
                        improved = True
            if not improved:
                break
        return best

    def _verify_radial_disc_f32(
        self,
        img_f: np.ndarray,
        L: np.ndarray,
        S: np.ndarray,
        cy: int,
        cx: int,
        r: int,
        n_discs: int = 0,
        is_concentric: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Verify candidate disc step sharpness, achromaticity, sign-border safety & per-channel alpha."""
        h, w = L.shape
        total = h * w
        min_dim = min(h, w)
        if (cy < 0 or cy >= h or cx < 0 or cx >= w) and r < max(11, int(0.30 * min_dim)):
            return None

        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask_u8, (int(cx), int(cy)), int(r), 1, -1)
        inside = mask_u8 > 0
        area_in = int(inside.sum())
        out_area = total - area_in
        min_out_std = max(24, int(0.05 * total))
        min_out = max(8, int(0.012 * total)) if is_concentric else min_out_std
        if area_in < max(36, int(0.025 * total)) or out_area < min_out:
            return None
        f_clip = float((L[inside] >= self.radial_sky_clip_L).mean())
        L_in_std = float(L[inside].std())
        if f_clip > 0.75 or (f_clip >= 0.35 and L_in_std > 20.0):
            return None
        if float(np.median(S[inside])) > 40.0:
            return None

        in_dy, in_dx, out_dy, out_dx = _get_circle_boundary_offsets(r)
        iy, ix = cy + in_dy, cx + in_dx
        oy, ox = cy + out_dy, cx + out_dx
        ok = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w) & (oy >= 0) & (oy < h) & (ox >= 0) & (ox < w)
        ok_cnt = int(ok.sum())
        tight_corner = is_concentric and (ok_cnt < 16 or out_area < min_out_std)
        if ok_cnt < (8 if is_concentric else 16):
            return None

        iy_k, ix_k, oy_k, ox_k = iy[ok], ix[ok], oy[ok], ox[ok]
        lin, lout = L[iy_k, ix_k], L[oy_k, ox_k]
        u = lout < self.radial_sat_L_max
        u_cnt = int(u.sum())
        if u_cnt < (6 if tight_corner else 10):
            return None
        sat = ~u
        sat_cnt = int(sat.sum())
        if (
            sat_cnt >= 10
            and sat_cnt >= 0.12 * ok_cnt
            and float((lin[sat] < lout[sat] - 5.0).mean()) > 0.25
        ):
            return None

        iy_u, ix_u, oy_u, ox_u = iy_k[u], ix_k[u], oy_k[u], ox_k[u]
        dL = lin[u] - lout[u]
        dBGR = img_f[iy_u, ix_u] - img_f[oy_u, ox_u]
        sB, sG, sR = [float(np.median(dBGR[:, c])) for c in range(3)]
        med_dL = float(np.median(dL))
        pos_frac = float((dL > 2.5).mean())
        neg_frac = float((dL < -3.5).mean())
        pos_dL = dL[dL > 2.5]
        med_sin = float(np.median(S[iy_u, ix_u]))
        med_sout = float(np.median(S[oy_u, ox_u]))

        if self._is_centered_clean_sign(
            cy,
            cx,
            float(r),
            L,
            inside,
            med_sout,
            S=S,
            max_inner_sat=self.centered_sign_max_inner_sat,
        ):
            return None

        in2_dy, in2_dx, out2_dy, out2_dx = _get_ring2_offsets(r)
        y2i, x2i = cy + in2_dy, cx + in2_dx
        y2o, x2o = cy + out2_dy, cx + out2_dx
        ok2 = (y2i >= 0) & (y2i < h) & (x2i >= 0) & (x2i < w) & (y2o >= 0) & (y2o < h) & (x2o >= 0) & (x2o < w)
        if int(ok2.sum()) >= 6:
            l2i, l2o = L[y2i[ok2], x2i[ok2]], L[y2o[ok2], x2o[ok2]]
            u2 = l2o < self.radial_sat_L_max
            drop2 = float(np.median(l2i[u2] - l2o[u2])) if int(u2.sum()) >= 6 else med_dL
        else:
            drop2 = med_dL
        if med_dL < 0.55 * max(drop2, 1.0):
            return None

        if tight_corner:
            if pos_frac < 0.88 or med_dL < 10.0:
                return None
            is_overlap_bokeh = False
        else:
            is_overlap_bokeh = (
                n_discs >= 1
                and 0 <= cy < h
                and 0 <= cx < w
                and r <= max(11, int(0.28 * min_dim))
                and pos_frac >= 0.58
                and neg_frac <= 0.20
                and len(pos_dL) >= 12
                and float(np.median(pos_dL)) >= 15.0
                and med_sin <= 30.0
                and med_dL >= 5.5
                and L_in_std <= 18.0
            )
            if not (pos_frac >= self.radial_min_pos_frac or is_overlap_bokeh):
                return None

        if is_overlap_bokeh and pos_frac < self.radial_min_pos_frac:
            pm = dL > 2.5
            sB, sG, sR = [float(np.median(dBGR[pm, c])) for c in range(3)]
            step_ref = float(np.median(pos_dL))
        else:
            step_ref = med_dL

        min_c, max_c = min(sB, sG, sR), max(sB, sG, sR)
        st_lo, st_hi = self.radial_step_bounds
        max_spread = min(28.0, max(self.radial_max_achrom_spread, 0.45 * step_ref))
        min_rat = 0.65 if tight_corner else self.radial_min_channel_ratio
        if not (
            min_c >= (8.0 if tight_corner else 3.5)
            and min_c >= min_rat * max(max_c, 1e-3)
            and (max_c - min_c) <= max_spread
            and st_lo <= step_ref <= st_hi
            and med_sin <= self.radial_max_inner_sat
            and med_sin <= med_sout + 20.0
        ):
            return None
        if step_ref < 12.0 and (med_sin > 28.0 or med_sin > med_sout + 5.0):
            return None

        pin = img_f[iy_u, ix_u].mean(axis=1)
        pout = img_f[oy_u, ox_u].mean(axis=1)
        if (
            is_overlap_bokeh
            and pos_frac < self.radial_min_pos_frac
            and int(((pin - pout) > 6.0).sum()) >= 10
        ):
            good = (pin - pout) > 6.0
        else:
            good = (pin - pout) > 2.5
        if int(good.sum()) < (6 if tight_corner else 8):
            return None

        alpha_sc = float(
            np.median((pin[good] - pout[good]) / np.maximum(255.0 - pout[good], 18.0))
        )
        in_rim_med = float(np.median(pin[good]))
        out_rim_med = float(np.median(pout[good]))
        alpha_rim_max = (in_rim_med - out_rim_med + 3.0) / max(255.0 - out_rim_med, 18.0)
        alpha_sc = min(alpha_sc, max(0.0, alpha_rim_max))
        if alpha_sc < max(self.alpha_bounds[0], 0.04):
            return None

        lo_r, hi_r = self.radial_channel_alpha_range
        alphas_c: List[float] = []
        for c in range(3):
            pc_in = img_f[iy_u, ix_u, c][good]
            pc_out = img_f[oy_u, ox_u, c][good]
            ac = float(np.median((pc_in - pc_out) / np.maximum(255.0 - pc_out, 18.0)))
            ac_cap = (float(np.median(pc_in)) - float(np.median(pc_out)) + 3.0) / max(
                255.0 - float(np.median(pc_out)), 18.0
            )
            ac = float(np.clip(min(ac, max(0.0, ac_cap)), lo_r * alpha_sc, hi_r * alpha_sc))
            alphas_c.append(ac)

        score = med_dL * (pos_frac ** 2.2) * min(1.0, float(u_cnt) / 28.0)
        return {
            "score": score,
            "cy": int(cy),
            "cx": int(cx),
            "r": int(r),
            "alpha": float(alpha_sc),
            "alphas_c": alphas_c,
            "pos_frac": pos_frac,
            "med_dL": med_dL,
            "mask_u8": mask_u8,
            "inside": inside,
        }

    def _level_radial_discs_f32(
        self,
        img_f: np.ndarray,
        init_centers: List[Tuple[int, int]],
        stages: Optional[List[np.ndarray]] = None,
        titles: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Phase 1A: Iterative greedy peel-and-rediscover discrete circle unblending
        with joint (cy, cx, r) alignment, concentric-first fast path, and bounded
        per-channel smooth-toe removal.
        """
        h, w = img_f.shape[:2]
        min_dim = min(h, w)
        img = img_f.astype(np.float32).copy()
        seam_mask = np.zeros((h, w), dtype=bool)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        Y_g, X_g = np.ogrid[:h, :w]

        min_r_glob = max(6, int(0.14 * min_dim))
        off_min_r = max(11, int(0.30 * min_dim))
        used_discs: List[Tuple[int, int, int]] = []
        prev_centers: List[Tuple[int, int]] = []
        n_discs = 0

        for pass_idx in range(self.max_disc_passes):
            L, _, _ = self._to_lab_f32(img)
            S = self._to_hsv_s_f32(img)
            D = img.min(axis=2)
            L_pad, C_pad, pad = self._make_padded_LC_f32(L, img)
            best_verified: Optional[Dict[str, Any]] = None
            unsat_m = L < self.radial_sat_L_max

            # Fast Path 1: Concentric radii scan with 1D unsaturated radial-drop prefilter
            for cy_p, cx_p in prev_centers:
                dist = np.round(np.sqrt((Y_g - cy_p) ** 2 + (X_g - cx_p) ** 2)).astype(np.int32)
                r_max_p = min(
                    int(dist.max()) + 1,
                    int(1.45 * max(h, w)),
                )
                r_min_p = max(
                    min_r_glob,
                    int(np.hypot(np.clip(cy_p, 0, h - 1) - cy_p, np.clip(cx_p, 0, w - 1) - cx_p)),
                )
                if r_min_p >= r_max_p - 1:
                    continue
                d_flat = dist.ravel()
                m_ok = (d_flat < r_max_p) & unsat_m.ravel()
                cnt = np.bincount(d_flat[m_ok], minlength=r_max_p).astype(np.float32)
                l_sum = np.bincount(
                    d_flat[m_ok], weights=L.ravel()[m_ok], minlength=r_max_p
                ).astype(np.float32)
                mean_L = np.where(cnt >= 2, l_sum / np.maximum(cnt, 1.0), -1.0)
                for rr in range(r_min_p, r_max_p - 1):
                    rm2, rp2 = max(0, rr - 2), min(r_max_p - 1, rr + 2)
                    if (
                        mean_L[rm2] < 0
                        or mean_L[rp2] < 0
                        or (mean_L[rm2] - mean_L[rp2]) < 1.0
                    ):
                        continue
                    if any(
                        np.hypot(cy_p - y0, cx_p - x0) <= 2.5 and abs(rr - ro) <= 2
                        for y0, x0, ro in used_discs
                    ):
                        continue
                    ev = self._score_fine_shifts_f32(
                        L_pad, pad, h, w, cy_p, cx_p, rr, wide=False, is_concentric=True
                    )
                    if ev is None:
                        continue
                    if any(
                        np.hypot(ev[1] - y0, ev[2] - x0) <= 2.5 and abs(ev[3] - ro) <= 2
                        for y0, x0, ro in used_discs
                    ):
                        continue
                    ver = self._verify_radial_disc_f32(
                        img, L, S, ev[1], ev[2], ev[3], n_discs=n_discs, is_concentric=True
                    )
                    if ver is not None and (
                        best_verified is None or ver["score"] > best_verified["score"]
                    ):
                        best_verified = ver

            # Path 2: Multi-source seeds -> deduplicated top-8 coarse candidates -> snap -> verify
            if best_verified is None:
                seeds = self._find_glare_seeds_f32(img, L, S)
                if pass_idx == 0 and init_centers:
                    for cy_i, cx_i in init_centers:
                        if all(np.hypot(cy_i - y0, cx_i - x0) > 3.5 for y0, x0 in seeds):
                            seeds.insert(0, (int(cy_i), int(cx_i)))
                coarse_pool: List[Tuple[float, int, int, int, int]] = []
                for cy0, cx0 in seeds:
                    dist_f = np.sqrt((Y_g - cy0) ** 2 + (X_g - cx0) ** 2)
                    dist = np.round(dist_f).astype(np.int32)
                    r_max = min(int(dist.max()) + 1, int(1.45 * max(h, w)))
                    min_r = max(
                        min_r_glob,
                        int(np.hypot(np.clip(cy0, 0, h - 1) - cy0, np.clip(cx0, 0, w - 1) - cx0)),
                    )
                    if min_r >= r_max - 2:
                        continue
                    d_flat = dist.ravel()
                    m_ok = d_flat < r_max
                    cnt = np.bincount(d_flat[m_ok], minlength=r_max).astype(np.float32)
                    d_sum = np.bincount(
                        d_flat[m_ok], weights=D.ravel()[m_ok], minlength=r_max
                    ).astype(np.float32)
                    mean_D = np.where(cnt >= 5, d_sum / np.maximum(cnt, 1.0), -1.0)
                    r_peaks: List[Tuple[float, int]] = []
                    for r in range(min_r, r_max - 2):
                        rm2, rp2 = max(0, r - 2), min(r_max - 1, r + 2)
                        if cnt[r] < 6 or mean_D[rm2] < 0 or mean_D[rp2] < 0:
                            continue
                        drop = float(mean_D[rm2] - mean_D[rp2])
                        if drop >= 3.5:
                            r_peaks.append((drop, r))
                    r_peaks.sort(reverse=True)
                    cand_rs: List[int] = []
                    for _, r in r_peaks:
                        if all(abs(r - cr) >= 4 for cr in cand_rs):
                            cand_rs.append(r)
                        if len(cand_rs) >= 3:
                            break
                    for r0 in cand_rs:
                        best_c = None
                        for dr in (-2, 0, 2, 3):
                            rr = r0 + dr
                            if rr < min_r_glob or rr >= r_max + 2:
                                continue
                            ev = self._score_coarse_ring2_f32(L_pad, C_pad, pad, cy0, cx0, rr)
                            if ev is not None and (best_c is None or ev[0] > best_c[0]):
                                best_c = ev
                        if best_c is not None:
                            _, cy1, cx1, r1 = best_c
                            if (
                                cy1 <= -2 or cy1 >= h + 1 or cx1 <= -2 or cx1 >= w + 1
                            ) and r1 < off_min_r - 2:
                                continue
                            coarse_pool.append((best_c[0], cy1, cx1, r1, r_max + 2))

                coarse_pool.sort(reverse=True)
                uniq_c: List[Tuple[float, int, int, int, int]] = []
                for sc_c, cy1, cx1, r1, rmax1 in coarse_pool:
                    if all(
                        np.hypot(cy1 - y0, cx1 - x0) > 3.5 or abs(r1 - ro) > 3
                        for _, y0, x0, ro, _ in uniq_c
                    ):
                        uniq_c.append((sc_c, cy1, cx1, r1, rmax1))
                    if len(uniq_c) >= 8:
                        break

                snapped_seen = set()
                for _, cy1, cx1, r1, rmax1 in uniq_c:
                    best_f = self._snap_circle_exact_f32(
                        L_pad, pad, h, w, cy1, cx1, r1, min_r_glob, rmax1
                    )
                    if best_f is None:
                        continue
                    key = (best_f[1], best_f[2], best_f[3])
                    if key in snapped_seen:
                        continue
                    snapped_seen.add(key)
                    if any(
                        np.hypot(key[0] - y0, key[1] - x0) <= 2.5 and abs(key[2] - ro) <= 2
                        for y0, x0, ro in used_discs
                    ):
                        continue
                    ver = self._verify_radial_disc_f32(
                        img, L, S, key[0], key[1], key[2], n_discs=n_discs, is_concentric=False
                    )
                    if ver is not None and (
                        best_verified is None or ver["score"] > best_verified["score"]
                    ):
                        best_verified = ver
                        if ver["score"] >= 20.0 and ver["pos_frac"] >= 0.90:
                            break

            if best_verified is None:
                break

            cy_f, cx_f, r_f = best_verified["cy"], best_verified["cx"], best_verified["r"]
            inside = best_verified["inside"]
            for ch in range(3):
                img[inside, ch] = self._smooth_veil_gamma_unblend_f32(
                    img[inside, ch], best_verified["alphas_c"][ch]
                )
            used_discs.append((cy_f, cx_f, r_f))
            if all(np.hypot(cy_f - y0, cx_f - x0) > 2.5 for y0, x0 in prev_centers):
                prev_centers.insert(0, (cy_f, cx_f))
            seam_mask |= (cv2.dilate(best_verified["mask_u8"], k3, iterations=1) > 0) & (
                cv2.erode(best_verified["mask_u8"], k3, iterations=1) == 0
            )
            n_discs += 1
            if stages is not None and titles is not None:
                stages.append(np.clip(img, 0, 255).astype(np.uint8)[:, :, ::-1])
                titles.append(f"Radial r={r_f} (α={best_verified['alpha']:.2f})")

        if seam_mask.any():
            med3 = cv2.medianBlur(np.clip(img, 0, 255).astype(np.uint8), 3).astype(np.float32)
            fix = seam_mask & (np.abs(img - med3).max(axis=2) > self.seam_diff_thr)
            img[fix] = np.float32(0.7) * med3[fix] + np.float32(0.3) * img[fix]
        return img, n_discs

    def _level_achromatic_lobes_f32(
        self,
        img_f: np.ndarray,
        stages: Optional[List[np.ndarray]] = None,
        titles: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Phase 1B: Border-aware dark-channel achromatic lobe smooth-toe unblending."""
        img = img_f.astype(np.float32).copy()
        h, w = img.shape[:2]
        total = h * w
        eff_min = max(22, int(0.06 * total))
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k3_rect = np.ones((3, 3), dtype=np.uint8)
        prev_blobs: List[np.ndarray] = []

        for _ in range(self.max_blob_passes):
            L, _, _ = self._to_lab_f32(img)
            S = self._to_hsv_s_f32(img)
            D = img.min(axis=2)
            C = img.max(axis=2) - D
            p5, p95 = np.percentile(D, [5, 95])
            if (p95 - p5) < 10.0:
                break

            leveled = False
            for delta in (6.0, 10.0, 16.0):
                raw = ((D >= (p95 - delta)) & (C <= 36.0)).astype(np.uint8)
                er = cv2.erode(raw, k3)
                plat = (cv2.dilate(er, k3_rect) & raw) if er.sum() >= eff_min else raw
                n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(plat)
                valid = [
                    i
                    for i in range(1, n_lbl)
                    if eff_min <= stats[i, cv2.CC_STAT_AREA] < 0.88 * total
                ]
                valid.sort(key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)

                for bid in valid:
                    blob = (lbls == bid).astype(np.uint8)
                    dil_b = cv2.dilate(blob, k3, iterations=1)
                    for pb in prev_blobs:
                        if (dil_b & pb).sum() >= 0.25 * pb.sum() and blob.sum() > pb.sum():
                            blob = blob | pb
                    blob = self._fill_interior_holes(blob)

                    touches = bool(
                        blob[0, :].any()
                        or blob[-1, :].any()
                        or blob[:, 0].any()
                        or blob[:, -1].any()
                    )
                    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    perim = cv2.arcLength(cnts[0], True) if cnts else 1.0
                    circ = 4.0 * np.pi * float(blob.sum()) / (perim * perim + 1e-5)
                    if circ < (0.44 if touches else 0.58):
                        continue

                    d1 = cv2.dilate(blob, k3, iterations=1)
                    d3 = cv2.dilate(blob, k3, iterations=3)
                    out_rim = (d3 > 0) & (d1 == 0)
                    if out_rim.sum() < 4:
                        out_rim = (cv2.dilate(blob, k3, iterations=2) > 0) & (blob == 0)
                    in_rim = (blob > 0) & (cv2.erode(blob, k3, iterations=1) == 0)
                    if out_rim.sum() < 4 or in_rim.sum() < 4:
                        continue

                    if float(np.median(S[in_rim])) > 48.0:
                        continue
                    out_p25, out_p75 = np.percentile(L[out_rim], [25, 75])
                    if (float(np.median(L[in_rim])) - float(out_p75)) < 8.0:
                        continue
                    if float(out_p75 - out_p25) > self.lobe_max_out_iqr:
                        continue

                    in_bgr = np.median(img[in_rim], axis=0)
                    out_bgr = np.median(img[out_rim], axis=0)
                    steps = in_bgr - out_bgr
                    if (
                        steps.min() < 7.0
                        or (steps.max() - steps.min()) > self.lobe_max_achrom_spread
                        or steps.mean() > self.lobe_step_bounds[1]
                    ):
                        continue

                    alpha_est = (float(in_bgr.mean()) - float(out_bgr.mean())) / max(
                        255.0 - float(out_bgr.mean()), 20.0
                    )
                    if alpha_est >= 0.05:
                        img[blob > 0] = self._smooth_veil_gamma_unblend_f32(
                            img[blob > 0], alpha_est
                        )
                        prev_blobs.append(blob.copy())
                        if stages is not None and titles is not None:
                            stages.append(np.clip(img, 0, 255).astype(np.uint8)[:, :, ::-1])
                            titles.append(f"Lobe {int(blob.sum())}px (α={alpha_est:.2f})")
                        leveled = True
                        break
                if leveled:
                    break
            if not leveled:
                break
        return img

    # ------------------------------------------------------------------ #
    # Public Method 2: Iterative Gamma Glare Removal
    # ------------------------------------------------------------------ #
    def remove_glare(
        self,
        bgr: np.ndarray,
        check_first: bool = True,
        detection_info: Optional[Dict[str, Any]] = None,
        return_stages: bool = False,
    ) -> Union[
        np.ndarray,
        Tuple[np.ndarray, List[np.ndarray], List[str], Dict[str, Any]],
    ]:
        """
        Remove glare via pure-float32 unblending + hue-preserving iterative (+B -> γ):

          Stage 0: Optional detect_glare(bgr) gate so clean/rain/shadow signs bypass untouched.
          Phase 0: Shape-agnostic 5x5 bright-outlier despiking across BGR channels.
          Phase 1: Radial gradient-arc + dark-channel achromatic lobe C^1 smooth-toe unblending.
          Phase 2: Hue-preserving float32 Iterative Gamma (+B -> γ) on LAB luminance L
                   with p92 anchor and dark-sign early stop.
          Phase 3: Float32 bilateral filter on L + optional dark γ<1 + Capped Global CLHE
                   + denoised Phase-1 LAB (a, b) chroma re-attachment (always preserves color data).

        Returns:
          Restored uint8 BGR image, or (final_bgr, stages, titles, info) if return_stages=True.
        """
        self._validate_bgr(bgr)
        stages: Optional[List[np.ndarray]] = [] if return_stages else None
        titles: Optional[List[str]] = [] if return_stages else None

        if check_first:
            info = detection_info if detection_info is not None else self.detect_glare(bgr)[1]
            has_glare = info.get("cue") in (
                "GLOBAL_VEIL",
                "SPECULAR_WASH",
                "ACHROM_LOBE",
                "RADIAL_GLARE",
            )
            if not has_glare:
                out = bgr.copy()
                if self.enable_post_dark_boost:
                    L_f, a_f, b_f = self._to_lab_f32(bgr.astype(np.float32))
                    if float(np.median(L_f)) < self.post_dark_med_thr:
                        L_new = self._apply_dark_gamma_boost_f32(L_f)
                        out_lab = np.stack([L_new / np.float32(2.55), a_f, b_f], axis=2).astype(
                            np.float32
                        )
                        out = np.clip(
                            cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR) * 255.0, 0, 255
                        ).astype(np.uint8)
                        if stages is not None and titles is not None:
                            stages.append(out[:, :, ::-1])
                            titles.append(f"Bypass Glare ({info.get('cue')}) + Dark-γ")
                            return out, stages, titles, info
                        return out
                if stages is not None and titles is not None:
                    stages.append(out[:, :, ::-1])
                    titles.append(f"Bypassed ({info.get('cue')})")
                    return out, stages, titles, info
                return out
        else:
            info = detection_info if detection_info is not None else {"cue": "FORCED", "centers": []}

        img = bgr.astype(np.float32)

        # Phase 0 (optional, disabled by default): 5x5 despiking smears thin white strokes on small crops
        if self.enable_despike:
            img = self._despike_compact_f32(
                img, self.despike_diff_min, self.despike_pct_min, self.despike_max_area
            )
            if stages is not None and titles is not None:
                stages.append(np.clip(img, 0, 255).astype(np.uint8)[:, :, ::-1])
                titles.append("5x5 Despiked")

        # Phase 1: Joint float32 disc peeling (+ optional post-peel despiking) & irregular-lobe fallback
        init_centers = [(int(c[0]), int(c[1])) for c in info.get("centers", [])]
        img, n_discs = self._level_radial_discs_f32(
            img, init_centers, stages=stages, titles=titles
        )
        if self.enable_despike:
            img = self._despike_compact_f32(
                img,
                self.post_despike_diff_min,
                self.post_despike_pct_min,
                self.post_despike_max_area,
            )
            if stages is not None and titles is not None and n_discs > 0:
                stages.append(np.clip(img, 0, 255).astype(np.uint8)[:, :, ::-1])
                titles.append("Post-Peel Despiked")
        if n_discs == 0:
            img = self._level_achromatic_lobes_f32(img, stages=stages, titles=titles)

        # Extract linear unblended LAB (a, b) before non-linear gamma
        I, a1, b1 = self._to_lab_f32(img)
        if self.enable_phase3_post:
            s_p90_p1 = float(np.percentile(self._to_hsv_s_f32(img), 90))
            a_sm, b_sm = self._prepare_chroma_f32(a1, b1, s_p90_p1)
        else:
            a_sm, b_sm = a1, b1

        # Phase 2: Hue-preserving float32 Iterative Gamma (+B -> γ) on LAB luminance L
        for it in range(self.max_iters):
            p10, p50, p92 = np.percentile(I, [10, 50, 92])
            if (p10 <= self.stop_p10 and (p92 - p10) >= self.stop_spread) or (
                p50 < self.dark_guard_p50 and p92 < self.dark_guard_p92
            ):
                break
            boost = max(0.0, float(self.p92_anchor - p92))
            I_b = np.clip(I + np.float32(boost), 0.0, 254.0).astype(np.float32)
            I = (
                np.float32(255.0) * ((I_b / np.float32(255.0)) ** np.float32(self.gamma))
            ).astype(np.float32)
            if stages is not None and titles is not None:
                st_lab = np.stack(
                    [np.clip(I, 0.0, 255.0) / np.float32(2.55), a_sm, b_sm], axis=2
                ).astype(np.float32)
                st_rgb = np.clip(cv2.cvtColor(st_lab, cv2.COLOR_LAB2RGB) * 255.0, 0, 255).astype(
                    np.uint8
                )
                stages.append(st_rgb)
                titles.append(
                    f"Iter {it + 1}: +B({boost:.0f})→γ={self.gamma}"
                    if boost > 0.5
                    else f"Iter {it + 1}: γ={self.gamma}"
                )

        # Phase 3: Optional finishing (disabled by default; downstream ContrastEnhancer/Unsharp handle this)
        if self.enable_phase3_post:
            I_sm = cv2.bilateralFilter(
                I.astype(np.float32),
                d=self.bilateral_d,
                sigmaColor=self.bilateral_sigma_color,
                sigmaSpace=self.bilateral_sigma_space,
            )
            if self.enable_post_dark_boost:
                I_sm = self._apply_dark_gamma_boost_f32(I_sm)
            L_clhe = (
                cv2.createCLAHE(
                    clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_tile_grid
                )
                .apply(np.clip(I_sm, 0.0, 255.0).astype(np.uint8))
                .astype(np.float32)
            )
            delta = np.clip(
                L_clhe - I_sm,
                np.float32(-self.clahe_max_delta),
                np.float32(self.clahe_max_delta),
            )
            L_final = np.clip(
                I_sm + np.float32(self.clahe_blend) * delta, 0.0, 255.0
            ).astype(np.float32)
        else:
            I_sm = np.clip(I, 0.0, 255.0).astype(np.float32)
            if self.enable_post_dark_boost:
                I_sm = self._apply_dark_gamma_boost_f32(I_sm)
            L_final = I_sm
        out_lab = np.stack(
            [L_final / np.float32(2.55), a_sm, b_sm], axis=2
        ).astype(np.float32)
        final_bgr = np.clip(
            cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR) * 255.0, 0, 255
        ).astype(np.uint8)

        if stages is not None and titles is not None:
            return final_bgr, stages, titles, info
        return final_bgr
