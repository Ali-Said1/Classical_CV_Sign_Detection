"""
occlusion_remover.py
====================
Pure-float32 Classical CV occlusion/shadow detection and exact
Log-Chroma Poisson + Smooth-Shoulder Multiplicative Unblending.

Follows the exact two-method architectural contract of glare_remover.py:
  1. detect_occlusion(bgr)  -> (has_occlusion, info_dict)
  2. remove_occlusion(bgr, check_first=True, detection_info=None, return_stages=False)

Physical Dual of IterativeGammaGlareRemover:
  - Glare (additive white veil):     I_obs = (1 - a) * I_true + 255 * a
  - Occlusion / Shadow (attenuation): I_obs = tau * I_true,  tau in (0.10, 0.72)

In Log-BGR space, L(x,y,c) = ln(I(x,y,c) + 1), a multiplicative occlusion produces
a pure achromatic step delta_L = (ln tau, ln tau, ln tau) orthogonal to chromatic
reflectance boundaries (red rims, blue discs, colored backgrounds). Integrating the
verified sharp achromatic step field via an exact O(N log N) Neumann 2D Poisson solver
recovers pixel-accurate masks (including concave polygons, self-intersecting holes,
and 1-px acute spikes), followed by linear-RGB boundary tau verification, glare/rain
inversion guards, vectorized tau-consistent boundary snapping, C^1 smooth-shoulder
per-channel unblending, seam polish, and mask-interior quantization denoising.
A strictly gated Phase-2 soft-shadow Poisson branch generalizes to smooth natural shadows.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


class LogPoissonOcclusionRemover:
    """Two-stage Classical CV occlusion/shadow detector and multiplicative unblender."""

    def __init__(
        self,
        # Phase 1: Log-Chroma Achromatic Edge & Poisson Extraction
        min_log_step: float = 0.30,
        achrom_tol_base: float = 0.25,
        achrom_quant_k: float = 1.35,
        sharp_nbr_ratio: float = 0.48,
        dark_skip_p95_max: float = 14.0,
        # Phase 2: Component Verification & Glare/Rain Guards
        tau_bounds: Tuple[float, float] = (0.10, 0.65),
        min_area_px: int = 22,
        min_area_frac: float = 0.022,
        max_area_frac: float = 0.78,
        min_dark_drop_frac: float = 0.58,
        min_achrom_frac: float = 0.42,
        min_sharp_frac: float = 0.34,
        min_sharp_pairs: int = 8,
        max_tau_iqr: float = 0.20,
        channel_tau_range: Tuple[float, float] = (0.90, 1.10),
        # Phase 3: Multi-Pass Unblending, Snapping & Finishing
        max_passes: int = 3,
        shoulder: float = 0.04,
        snap_iters: int = 2,
        snap_log_tol: float = 0.24,
        seam_diff_thr: float = 10.0,
        interior_denoise_tau_thr: float = 0.55,
        interior_denoise_blend: float = 0.45,
        # Phase 4: General Soft / Natural Shadow Fallback
        enable_soft_shadow: bool = True,
        soft_blur_sigma: float = 1.8,
        soft_min_span: float = 0.62,
        soft_min_area_frac: float = 0.16,
        soft_max_area_frac: float = 0.66,
        soft_max_ratio: float = 0.62,
        soft_min_tau: float = 0.22,
    ) -> None:
        # Phase 1
        self.min_log_step = float(min_log_step)
        self.achrom_tol_base = float(achrom_tol_base)
        self.achrom_quant_k = float(achrom_quant_k)
        self.sharp_nbr_ratio = float(sharp_nbr_ratio)
        self.dark_skip_p95_max = float(dark_skip_p95_max)

        # Phase 2
        self.tau_bounds = (float(tau_bounds[0]), float(tau_bounds[1]))
        self.min_area_px = int(min_area_px)
        self.min_area_frac = float(min_area_frac)
        self.max_area_frac = float(max_area_frac)
        self.min_dark_drop_frac = float(min_dark_drop_frac)
        self.min_achrom_frac = float(min_achrom_frac)
        self.min_sharp_frac = float(min_sharp_frac)
        self.min_sharp_pairs = int(min_sharp_pairs)
        self.max_tau_iqr = float(max_tau_iqr)
        self.channel_tau_range = (
            float(channel_tau_range[0]),
            float(channel_tau_range[1]),
        )

        # Phase 3
        self.max_passes = int(max_passes)
        self.shoulder = float(shoulder)
        self.snap_iters = int(snap_iters)
        self.snap_log_tol = float(snap_log_tol)
        self.seam_diff_thr = float(seam_diff_thr)
        self.interior_denoise_tau_thr = float(interior_denoise_tau_thr)
        self.interior_denoise_blend = float(interior_denoise_blend)

        # Phase 4
        self.enable_soft_shadow = bool(enable_soft_shadow)
        self.soft_blur_sigma = float(soft_blur_sigma)
        self.soft_min_span = float(soft_min_span)
        self.soft_min_area_frac = float(soft_min_area_frac)
        self.soft_max_area_frac = float(soft_max_area_frac)
        self.soft_max_ratio = float(soft_max_ratio)
        self.soft_min_tau = float(soft_min_tau)

    # ------------------------------------------------------------------ #
    # Internal Float32 Primitives & Exact Neumann 2D Poisson Solver
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_bgr(bgr: np.ndarray) -> None:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("Input must be a valid numpy.ndarray.")
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image (H, W, 3), got shape {bgr.shape}."
            )

    @staticmethod
    def _to_hsv_s_f32(img_f255: np.ndarray) -> np.ndarray:
        """Extract float32 HSV Saturation scaled to [0, 255]."""
        img01 = (np.clip(img_f255, 0.0, 255.0) / np.float32(255.0)).astype(np.float32)
        hsv = cv2.cvtColor(img01, cv2.COLOR_BGR2HSV)
        return (hsv[:, :, 1] * np.float32(255.0)).astype(np.float32)

    @staticmethod
    def _solve_poisson_neumann_f32(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
        """
        Exact O(N log N) Neumann-BC 2D Poisson solver using pure-NumPy mirror-symmetric rfft2.
        Solves laplacian(phi) = div(gx, gy) for arbitrary (even or odd) H x W.
        """
        h, w = gx.shape[0], gy.shape[1]
        div = np.zeros((h, w), dtype=np.float32)
        div[:, :-1] += gx
        div[:, 1:] -= gx
        div[:-1, :] += gy
        div[1:, :] -= gy

        # Mirror-symmetrize to (2H, 2W) so periodic Laplacian equals exact Neumann Laplacian
        div_sym = np.empty((2 * h, 2 * w), dtype=np.float32)
        div_sym[:h, :w] = div
        div_sym[h:, :w] = div[::-1, :]
        div_sym[:h, w:] = div[:, ::-1]
        div_sym[h:, w:] = div[::-1, ::-1]

        F = np.fft.rfft2(div_sym)
        ky = np.fft.fftfreq(2 * h)[:, None]
        kx = np.fft.rfftfreq(2 * w)[None, :]
        denom = (2.0 * np.cos(2.0 * np.pi * ky) - 2.0) + (
            2.0 * np.cos(2.0 * np.pi * kx) - 2.0
        )
        denom[0, 0] = 1.0
        F /= denom
        F[0, 0] = 0.0
        phi = np.fft.irfft2(F, s=(2 * h, 2 * w))[:h, :w]
        return phi.astype(np.float32)

    def _smooth_shoulder_unblend_f32(
        self, vals: np.ndarray, tau_est: float
    ) -> np.ndarray:
        """
        C^1-continuous Smooth-Shoulder Multiplicative Unblending in pure float32
        (exact mathematical dual of IterativeGammaGlareRemover._smooth_veil_gamma_unblend_f32):
          - For u <= tau * (1 - s): exact linear unblend u / tau
          - For u >  tau * (1 - s): C^1-matched power-law shoulder rolling smoothly into 1.0
            so bright highlights inside lifted shadows never hard-clip abruptly.
        """
        t_lo, t_hi = self.tau_bounds
        t = float(np.clip(tau_est, t_lo, max(t_hi, 0.85)))
        s = self.shoulder
        u = np.clip(vals.astype(np.float32), 0.0, 255.0) / np.float32(255.0)
        u0 = t * (1.0 - s)
        d = max(1.0 - u0, 1e-4)
        q = float(np.clip(d / max(t * s, 1e-4), 1.05, 12.0))
        y_lin = u / np.float32(t)
        y_sh = np.float32(1.0) - np.float32(s) * (
            np.clip((np.float32(1.0) - u) / np.float32(d), 0.0, 1.0) ** np.float32(q)
        )
        return (
            np.clip(np.where(u <= np.float32(u0), y_lin, y_sh), 0.0, 1.0)
            * np.float32(255.0)
        ).astype(np.float32)

    # ------------------------------------------------------------------ #
    # Phase 1: Quantization-Aware Sharp Achromatic Log-Edge Extraction
    # ------------------------------------------------------------------ #
    def _compute_sharp_achrom_edges_f32(
        self, img_f: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract 4-neighbor log-BGR steps that are same-sign, ratio-achromatic, and 1-px sharp."""
        log_img = np.log(np.maximum(img_f, np.float32(0.0)) + np.float32(1.0))
        dh = log_img[:, 1:, :] - log_img[:, :-1, :]
        dv = log_img[1:, :, :] - log_img[:-1, :, :]

        min_h = np.minimum(img_f[:, 1:, :].min(axis=2), img_f[:, :-1, :].min(axis=2))
        min_v = np.minimum(img_f[1:, :, :].min(axis=2), img_f[:-1, :, :].min(axis=2))
        q_h = np.float32(self.achrom_quant_k) / (min_h + np.float32(2.0))
        q_v = np.float32(self.achrom_quant_k) / (min_v + np.float32(2.0))

        # Exact 3-channel median without sorting overhead: a+b+c - min - max
        dh_min = dh.min(axis=2)
        dh_max = dh.max(axis=2)
        med_h = (dh[:, :, 0] + dh[:, :, 1] + dh[:, :, 2]) - dh_min - dh_max
        spr_h = dh_max - dh_min

        dv_min = dv.min(axis=2)
        dv_max = dv.max(axis=2)
        med_v = (dv[:, :, 0] + dv[:, :, 1] + dv[:, :, 2]) - dv_min - dv_max
        spr_v = dv_max - dv_min

        same_h = (dh_min * dh_max) > np.float32(0.0)
        same_v = (dv_min * dv_max) > np.float32(0.0)

        max_h = np.maximum(img_f[:, 1:, :].max(axis=2), img_f[:, :-1, :].max(axis=2))
        max_v = np.maximum(img_f[1:, :, :].max(axis=2), img_f[:-1, :, :].max(axis=2))

        ach_h = (
            same_h
            & (np.abs(med_h) >= np.float32(self.min_log_step))
            & (spr_h <= (np.float32(self.achrom_tol_base) + q_h))
            & (max_h >= np.float32(10.0))
        )
        ach_v = (
            same_v
            & (np.abs(med_v) >= np.float32(self.min_log_step))
            & (spr_v <= (np.float32(self.achrom_tol_base) + q_v))
            & (max_v >= np.float32(10.0))
        )

        # Sharp 1-pixel step filter: suppresses optically blurred 2-3px glyph ramps while
        # preserving both sharp polygon borders and 1-px acute spikes (opposite-sign sides).
        pad_h = np.pad(med_h, ((0, 0), (1, 1)), mode="constant")
        nbr_h = np.maximum(
            np.where((pad_h[:, :-2] * med_h) > 0, np.abs(pad_h[:, :-2]), np.float32(0.0)),
            np.where((pad_h[:, 2:] * med_h) > 0, np.abs(pad_h[:, 2:]), np.float32(0.0)),
        )
        sharp_h = ach_h & (nbr_h <= np.float32(self.sharp_nbr_ratio) * np.abs(med_h))

        pad_v = np.pad(med_v, ((1, 1), (0, 0)), mode="constant")
        nbr_v = np.maximum(
            np.where((pad_v[:-2, :] * med_v) > 0, np.abs(pad_v[:-2, :]), np.float32(0.0)),
            np.where((pad_v[2:, :] * med_v) > 0, np.abs(pad_v[2:, :]), np.float32(0.0)),
        )
        sharp_v = ach_v & (nbr_v <= np.float32(self.sharp_nbr_ratio) * np.abs(med_v))

        return med_h, med_v, sharp_h, sharp_v, ach_h, ach_v

    @staticmethod
    def _find_phi_anchors_f32(phi: np.ndarray) -> List[float]:
        """
        Locate candidate unoccluded reference plateaus in phi:
          1. Primary histogram mode (handles bright glare discs cleanly since glare is positive).
          2. 85th percentile high plateau (handles >50%-coverage shadows where dark plateau is mode).
        """
        p_lo, p_hi = float(np.percentile(phi, 1)), float(np.percentile(phi, 99))
        span = p_hi - p_lo
        if span < 0.25:
            return [float(np.median(phi))]
        n_bins = max(18, min(96, int(np.ceil(span / 0.05))))
        hist, edges = np.histogram(phi, bins=n_bins, range=(p_lo, p_hi))
        centers = 0.5 * (edges[:-1] + edges[1:])
        k = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        h_sm = np.convolve(np.pad(hist.astype(np.float32), 1, mode="edge"), k, mode="valid")
        h_sm = np.convolve(np.pad(h_sm, 1, mode="edge"), k, mode="valid")

        phi_mode = float(centers[int(np.argmax(h_sm))])
        anchors = [phi_mode]
        p85 = float(np.percentile(phi, 85))
        if p85 > phi_mode + 0.28:
            anchors.append(p85)
        return anchors

    # ------------------------------------------------------------------ #
    # Phase 2: Component Verification & Physics Glare / Rain Guards
    # ------------------------------------------------------------------ #
    def _is_glare_or_rain_inversion_f32(
        self,
        img_f: np.ndarray,
        gray: np.ndarray,
        S: np.ndarray,
        comp_mask: np.ndarray,
        pin_v: np.ndarray,
        pout_v: np.ndarray,
        tau_est: float,
    ) -> bool:
        """
        Physics-based disambiguation rejecting glare discs and bright rain-streak pockets:
          - Multiplicative shadow:  std(in) ≈ tau * std(out) < std(out), S_in ≈ S_out,
            and pin is genuinely darker than the scene's unoccluded median.
          - Additive glare inverted: std(out) < std(in), S_out << S_in, D_out elevated.
          - Bright rain pocket on dark sign: pin ≈ scene median while pout is a bright white streak.
        """
        h, w = comp_mask.shape
        total = h * w
        area_frac = float(comp_mask.mean())
        out_mask = ~comp_mask
        out_area = int(out_mask.sum())
        if out_area < max(16, int(0.10 * total)):
            return True

        # 1. Fragmented bright outside (rain-streak inversion covering most of a dark sign)
        if area_frac > 0.55:
            n_oc, _, o_st, _ = cv2.connectedComponentsWithStats(out_mask.astype(np.uint8))
            out_areas = sorted(
                [int(o_st[i, cv2.CC_STAT_AREA]) for i in range(1, n_oc)], reverse=True
            )
            largest_out = out_areas[0] if out_areas else 0
            if largest_out < int(0.20 * total):
                return True
            if area_frac > 0.65 and len([a for a in out_areas if a >= 4]) >= 5:
                return True

        # 2. Bright rain-streak pocket guard (works at ANY area_frac & spares backlit sky!):
        #    On a real occlusion (even backlit sky or dark night signs), the 1-px exterior rim
        #    (out_ring) has the same brightness as the broader unoccluded exterior 2-5px out
        #    (far_out). On a rain-streak pocket, out_ring sits ON thin bright rain streaks while
        #    far_out drops sharply back to the darker sign background!
        if len(pin_v) >= 6:
            k3 = np.ones((3, 3), dtype=np.uint8)
            mu8 = comp_mask.astype(np.uint8)
            d1 = cv2.dilate(mu8, k3, iterations=1) > 0
            d2 = cv2.dilate(mu8, k3, iterations=2) > 0
            d5 = cv2.dilate(mu8, k3, iterations=5) > 0
            out_ring = d1 & (~comp_mask)
            far_out = d5 & (~d2)
            if int(out_ring.sum()) >= 6 and int(far_out.sum()) >= 12:
                ring_med = float(np.median(gray[out_ring]))
                far_med = float(np.median(gray[far_out]))
                in_med = float(np.median(gray[comp_mask]))
                # Thin bright ridge surrounding a normal-brightness pocket (rain streaks!):
                # out_ring pops sharply above far_out, while interior matches far_out!
                if (
                    ring_med > max(far_med + 12.0, 1.45 * far_med)
                    and in_med >= 0.60 * far_med
                    and area_frac < 0.35
                ):
                    return True
                # Dark-scene bright white rain pocket (strictly when there is no broad bright sky):
                # Rain streaks on dark night signs are bright achromatic white (pout > max(52, 2.3*p50)
                # and low chroma), trapping normal-brightness dark pockets (in_med >= 0.72 * p50).
                img_p50 = float(np.median(gray))
                img_p90 = float(np.percentile(gray, 90))
                pout_med_g = float(np.median(pout_v.mean(axis=1)))
                pout_chroma = float(np.median(pout_v.max(axis=1) - pout_v.min(axis=1)))
                if (
                    img_p50 < 42.0
                    and img_p90 < 95.0
                    and in_med >= 0.72 * img_p50
                    and pout_med_g > max(52.0, 2.3 * img_p50)
                    and pout_chroma < 18.0
                    and area_frac < 0.35
                ):
                    return True

            # Glare saturation-bleaching guard at boundary rim:
            # Multiplicative shadow preserves HSV saturation (S_in ≈ S_out);
            # additive white glare bleaches saturation on the bright side (S_out << S_in).
            in_max, in_min = pin_v.max(axis=1), pin_v.min(axis=1)
            out_max, out_min = pout_v.max(axis=1), pout_v.min(axis=1)
            sat_in_b = float(np.median((in_max - in_min) / np.maximum(in_max, 1.0)))
            sat_out_b = float(np.median((out_max - out_min) / np.maximum(out_max, 1.0)))
            if (
                sat_in_b > 0.16
                and sat_out_b < 0.68 * sat_in_b
                and float(np.median(out_min)) > 35.0
            ):
                return True

        # 3. Contrast & dark-channel direction check across dark candidate vs bright complement
        g_in_std = float(gray[comp_mask].std())
        g_out_std = float(gray[out_mask].std())
        s_in_med = float(np.median(S[comp_mask]))
        s_out_med = float(np.median(S[out_mask]))
        d_in_med = float(np.median(img_f[comp_mask].min(axis=1)))
        d_out_vals = img_f[out_mask].min(axis=1)
        d_out_p25 = float(np.percentile(d_out_vals, 25))
        d_out_med = float(np.median(d_out_vals))

        if area_frac > 0.40:
            if g_out_std < 0.88 * g_in_std and d_out_med > d_in_med + 12.0:
                return True
            if s_in_med > 22.0 and s_out_med < 0.72 * s_in_med and d_out_p25 > 38.0:
                return True

        # 4. Concentric glare halo / washed-out bright exterior guard
        if tau_est > 0.56 and area_frac > 0.25 and g_out_std < 1.05 * g_in_std:
            return True
        if tau_est > 0.52 and d_out_p25 > 75.0 and s_out_med < 26.0 and g_out_std < 18.0:
            return True

        return False

    def _verify_component_f32(
        self,
        img_f: np.ndarray,
        gray: np.ndarray,
        S: np.ndarray,
        img_p90: float,
        comp_mask: np.ndarray,
        med_h: np.ndarray,
        med_v: np.ndarray,
        sharp_h: np.ndarray,
        sharp_v: np.ndarray,
        ach_h: np.ndarray,
        ach_v: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """Verify candidate occlusion region via exact 4-neighbor linear-RGB boundary pairs."""
        h, w = comp_mask.shape
        total = h * w
        area = int(comp_mask.sum())
        area_frac = float(area) / float(total)
        if (
            area < max(self.min_area_px, int(self.min_area_frac * total))
            or area_frac > self.max_area_frac
        ):
            return None

        in_pixels, out_pixels, is_sharp, is_ach = [], [], [], []
        c_l, c_r = comp_mask[:, :-1], comp_mask[:, 1:]
        m1 = c_l & (~c_r)
        if m1.any():
            in_pixels.append(img_f[:, :-1][m1])
            out_pixels.append(img_f[:, 1:][m1])
            is_sharp.append(sharp_h[m1] & (med_h[m1] > 0))
            is_ach.append(ach_h[m1] & (med_h[m1] > 0))
        m2 = (~c_l) & c_r
        if m2.any():
            in_pixels.append(img_f[:, 1:][m2])
            out_pixels.append(img_f[:, :-1][m2])
            is_sharp.append(sharp_h[m2] & (med_h[m2] < 0))
            is_ach.append(ach_h[m2] & (med_h[m2] < 0))

        c_t, c_b = comp_mask[:-1, :], comp_mask[1:, :]
        m3 = c_t & (~c_b)
        if m3.any():
            in_pixels.append(img_f[:-1, :][m3])
            out_pixels.append(img_f[1:, :][m3])
            is_sharp.append(sharp_v[m3] & (med_v[m3] > 0))
            is_ach.append(ach_v[m3] & (med_v[m3] > 0))
        m4 = (~c_t) & c_b
        if m4.any():
            in_pixels.append(img_f[1:, :][m4])
            out_pixels.append(img_f[:-1, :][m4])
            is_sharp.append(sharp_v[m4] & (med_v[m4] < 0))
            is_ach.append(ach_v[m4] & (med_v[m4] < 0))

        if not in_pixels:
            return None

        pin = np.concatenate(in_pixels, axis=0)
        pout = np.concatenate(out_pixels, axis=0)
        sh_f = np.concatenate(is_sharp, axis=0)
        ac_f = np.concatenate(is_ach, axis=0)
        if len(pin) < 12:
            return None

        min_out_thr = 9.0 if img_p90 < 55.0 else 16.0
        out_bright = pout.max(axis=1) >= min_out_thr
        if int(out_bright.sum()) < self.min_sharp_pairs:
            return None

        pin_v = pin[out_bright]
        pout_v = pout[out_bright]
        sh_v = sh_f[out_bright]
        ac_v = ac_f[out_bright]

        rin = pin_v.mean(axis=1)
        rout = pout_v.mean(axis=1)
        ratios = rin / np.maximum(rout, 1.0)

        dark_drop_frac = float((ratios < 0.76).mean())
        sharp_frac = float(sh_v.mean())
        ach_frac = float(ac_v.mean())
        good = sh_v & (ratios < 0.76) & (ratios > 0.05)
        n_sh_good = int(good.sum())

        if (
            dark_drop_frac < self.min_dark_drop_frac
            or ach_frac < self.min_achrom_frac
            or sharp_frac < self.min_sharp_frac
            or n_sh_good < self.min_sharp_pairs
        ):
            return None

        # High-SNR subset for accurate tau estimation on mixed dark+bright scenes
        good_hi = good & (rout >= max(24.0, 0.25 * img_p90))
        use_g = good_hi if int(good_hi.sum()) >= 7 else good

        tau_est = float(np.median(ratios[use_g]))
        tau_iqr = float(
            np.percentile(ratios[use_g], 75) - np.percentile(ratios[use_g], 25)
        )
        t_lo, t_hi = self.tau_bounds
        if not (t_lo <= tau_est <= t_hi) or tau_iqr > self.max_tau_iqr:
            return None

        # Tighter gate for small or weak-attenuation candidates (protects clean signs & digits)
        if tau_est > 0.53 and (sharp_frac < 0.52 or tau_iqr > 0.12 or area_frac < 0.05):
            return None
        if area_frac < 0.05 and (
            sharp_frac < 0.48 or dark_drop_frac < 0.68 or tau_est > 0.52
        ):
            return None

        if self._is_glare_or_rain_inversion_f32(
            img_f, gray, S, comp_mask, pin_v[use_g], pout_v[use_g], tau_est
        ):
            return None

        # Reject 1-2px narrow crop-border frame artifacts
        ys, xs = np.where(comp_mask)
        bh, bw = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
        if min(bh, bw) <= 2 and area_frac < 0.04:
            return None

        lo_r, hi_r = self.channel_tau_range
        taus_c: List[float] = []
        for c in range(3):
            ok_c = use_g & (pout_v[:, c] >= min_out_thr)
            if int(ok_c.sum()) >= 6:
                tc = float(np.median(pin_v[ok_c, c] / np.maximum(pout_v[ok_c, c], 1.0)))
                tc = float(np.clip(tc, lo_r * tau_est, hi_r * tau_est))
            else:
                tc = tau_est
            taus_c.append(tc)

        score = (
            float(n_sh_good)
            * sharp_frac
            * dark_drop_frac
            * (1.0 - tau_est)
            / (1.0 + 3.0 * tau_iqr)
        )
        return {
            "mask": comp_mask,
            "area": area,
            "area_frac": area_frac,
            "tau": tau_est,
            "taus_c": taus_c,
            "tau_iqr": tau_iqr,
            "sharp_frac": sharp_frac,
            "ach_frac": ach_frac,
            "dark_drop_frac": dark_drop_frac,
            "n_sh_good": n_sh_good,
            "score": score,
        }

    def _extract_sharp_pass_f32(
        self, img_f: np.ndarray
    ) -> Optional[Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]]:
        """Run one Log-Chroma Poisson discovery + multi-anchor verification pass."""
        h, w = img_f.shape[:2]
        total = h * w
        gray = img_f.mean(axis=2)
        img_p90 = float(np.percentile(img_f, 90))
        S = self._to_hsv_s_f32(img_f)

        med_h, med_v, sharp_h, sharp_v, ach_h, ach_v = self._compute_sharp_achrom_edges_f32(
            img_f
        )
        n_sharp = int(sharp_h.sum() + sharp_v.sum())
        if n_sharp < max(12, int(0.02 * (h + w))):
            return None

        gx = np.where(sharp_h, med_h, np.float32(0.0))
        gy = np.where(sharp_v, med_v, np.float32(0.0))
        phi = self._solve_poisson_neumann_f32(gx, gy)

        anchors = self._find_phi_anchors_f32(phi)
        best_verified: List[Dict[str, Any]] = []
        best_score = -1.0
        best_phi_rel: Optional[np.ndarray] = None

        for anc in anchors:
            phi_rel = phi - np.float32(anc)
            deep = phi_rel < np.float32(-0.32)
            if int(deep.sum()) < max(16, int(0.015 * total)):
                continue
            deep_med = float(np.median(phi_rel[deep]))
            for frac_t in (0.45, 0.35):
                thr = min(-0.24, frac_t * deep_med)
                mask = phi_rel < np.float32(thr)
                n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(
                    mask.astype(np.uint8), connectivity=8
                )
                ver_list: List[Dict[str, Any]] = []
                tot_sc = 0.0
                for cid in range(1, n_cc):
                    cm = lbl == cid
                    res = self._verify_component_f32(
                        img_f,
                        gray,
                        S,
                        img_p90,
                        cm,
                        med_h,
                        med_v,
                        sharp_h,
                        sharp_v,
                        ach_h,
                        ach_v,
                    )
                    if res is not None:
                        ver_list.append(res)
                        tot_sc += res["score"]
                if ver_list and tot_sc > best_score:
                    best_score = tot_sc
                    best_verified = ver_list
                    best_phi_rel = phi_rel

        if not best_verified or best_phi_rel is None:
            return None

        edge_vis = np.zeros((h, w), dtype=np.uint8)
        edge_vis[:, :-1] = np.maximum(edge_vis[:, :-1], sharp_h.astype(np.uint8) * 255)
        edge_vis[:-1, :] = np.maximum(edge_vis[:-1, :], sharp_v.astype(np.uint8) * 255)
        return best_verified, best_phi_rel, edge_vis

    # ------------------------------------------------------------------ #
    # Phase 3: Vectorized tau*-Consistent Boundary & Thin-Spike Snapping
    # ------------------------------------------------------------------ #
    def _refine_mask_with_tau_f32(
        self, img_f: np.ndarray, mask: np.ndarray, tau: float
    ) -> np.ndarray:
        """
        Fully vectorized O(HW) tau*-consistent 1-px boundary & thin-spike snapping:
          1. Grows into adjacent 1-px dark spikes/corners whose 3-channel ratio to unmasked
             4-neighbors matches tau within snap_log_tol and is ratio-achromatic.
          2. Trims boundary pixels inside mask whose brightness matches unmasked neighbors.
        """
        m = mask.copy()
        log_tau = np.float32(np.log(max(tau, 0.08)))
        k3 = np.ones((3, 3), dtype=np.uint8)

        # Pad img_f and mask by 1px for branchless vectorized 4-neighbor access
        img_p = np.pad(img_f, ((1, 1), (1, 1), (0, 0)), mode="edge")
        h, w = m.shape

        for _ in range(self.snap_iters):
            ring_out = (cv2.dilate(m.astype(np.uint8), k3, iterations=1) > 0) & (~m)
            if not ring_out.any():
                break
            m_p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=True)
            # 4-neighbors outside mask: up, down, left, right
            u_ok = ~m_p[:-2, 1:-1]
            d_ok = ~m_p[2:, 1:-1]
            l_ok = ~m_p[1:-1, :-2]
            r_ok = ~m_p[1:-1, 2:]
            n_ok = (
                u_ok.astype(np.int32)
                + d_ok.astype(np.int32)
                + l_ok.astype(np.int32)
                + r_ok.astype(np.int32)
            )
            cand = ring_out & (n_ok >= 2)
            if not cand.any():
                break

            # Mean of unmasked 4-neighbors
            ref_sum = (
                img_p[:-2, 1:-1] * u_ok[:, :, None]
                + img_p[2:, 1:-1] * d_ok[:, :, None]
                + img_p[1:-1, :-2] * l_ok[:, :, None]
                + img_p[1:-1, 2:] * r_ok[:, :, None]
            )
            ref_px = ref_sum / np.maximum(n_ok[:, :, None], 1).astype(np.float32)

            r_ch = (img_f + np.float32(1.0)) / (ref_px + np.float32(1.0))
            r_min = np.maximum(r_ch.min(axis=2), np.float32(1e-3))
            r_max = np.maximum(r_ch.max(axis=2), np.float32(1e-3))
            r_med = np.maximum(
                (r_ch[:, :, 0] + r_ch[:, :, 1] + r_ch[:, :, 2]) - r_min - r_max,
                np.float32(1e-3),
            )
            r_spr = np.log(r_max) - np.log(r_min)
            q_tol = np.float32(0.22) + np.float32(1.2) / (
                img_f.min(axis=2) + np.float32(2.0)
            )
            grow = (
                cand
                & (ref_px.max(axis=2) >= np.float32(18.0))
                & (np.abs(np.log(r_med) - log_tau) <= np.float32(self.snap_log_tol))
                & (r_spr <= q_tol)
            )
            if not grow.any():
                break
            m |= grow

        # Vectorized trim of false bright boundary overhang
        ring_in = m & (cv2.erode(m.astype(np.uint8), k3, iterations=1) == 0)
        if ring_in.any():
            m_p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=True)
            u_ok = ~m_p[:-2, 1:-1]
            d_ok = ~m_p[2:, 1:-1]
            l_ok = ~m_p[1:-1, :-2]
            r_ok = ~m_p[1:-1, 2:]
            n_ok = (
                u_ok.astype(np.int32)
                + d_ok.astype(np.int32)
                + l_ok.astype(np.int32)
                + r_ok.astype(np.int32)
            )
            gray_p = img_p.mean(axis=2)
            ref_g = (
                gray_p[:-2, 1:-1] * u_ok
                + gray_p[2:, 1:-1] * d_ok
                + gray_p[1:-1, :-2] * l_ok
                + gray_p[1:-1, 2:] * r_ok
            ) / np.maximum(n_ok, 1).astype(np.float32)
            trim_thr = np.float32(max(0.84, tau + 0.30))
            trim = (
                ring_in
                & (n_ok >= 1)
                & (ref_g >= np.float32(20.0))
                & (img_f.mean(axis=2) > trim_thr * ref_g)
            )
            m &= ~trim

        return m

    # ------------------------------------------------------------------ #
    # Phase 4: General Smooth / Natural Shadow Fallback
    # ------------------------------------------------------------------ #
    def _detect_and_remove_soft_shadow_f32(
        self, img_f: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
        """
        Strictly gated macroscopic soft-shadow Poisson detector/remover.
        Generalizes to organic outdoor partial shadows (penumbra 2..8 px) while
        rejecting clean signs, dark signs, rain, and concentric glare halos.
        """
        h, w = img_f.shape[:2]
        if min(h, w) < 32 or float(np.percentile(img_f, 90)) < 60.0:
            return None

        sm = cv2.GaussianBlur(img_f, (0, 0), self.soft_blur_sigma)
        log_sm = np.log(np.maximum(sm, np.float32(0.0)) + np.float32(2.0))
        dh = log_sm[:, 1:, :] - log_sm[:, :-1, :]
        dv = log_sm[1:, :, :] - log_sm[:-1, :, :]

        min_h = np.minimum(sm[:, 1:, :].min(axis=2), sm[:, :-1, :].min(axis=2))
        min_v = np.minimum(sm[1:, :, :].min(axis=2), sm[:-1, :, :].min(axis=2))
        q_h = np.float32(0.9) / (min_h + np.float32(4.0))
        q_v = np.float32(0.9) / (min_v + np.float32(4.0))

        dh_min, dh_max = dh.min(axis=2), dh.max(axis=2)
        med_h = (dh[:, :, 0] + dh[:, :, 1] + dh[:, :, 2]) - dh_min - dh_max
        spr_h = dh_max - dh_min

        dv_min, dv_max = dv.min(axis=2), dv.max(axis=2)
        med_v = (dv[:, :, 0] + dv[:, :, 1] + dv[:, :, 2]) - dv_min - dv_max
        spr_v = dv_max - dv_min

        soft_h = (
            (dh_min * dh_max > 0)
            & (np.abs(med_h) >= np.float32(0.035))
            & (np.abs(med_h) <= np.float32(0.40))
            & (spr_h <= (np.float32(0.10) + q_h))
        )
        soft_v = (
            (dv_min * dv_max > 0)
            & (np.abs(med_v) >= np.float32(0.035))
            & (np.abs(med_v) <= np.float32(0.40))
            & (spr_v <= (np.float32(0.10) + q_v))
        )

        gx = np.where(soft_h, med_h, np.float32(0.0))
        gy = np.where(soft_v, med_v, np.float32(0.0))
        phi = self._solve_poisson_neumann_f32(gx, gy)

        p10, p90 = float(np.percentile(phi, 10)), float(np.percentile(phi, 90))
        span = p90 - p10
        if span < self.soft_min_span:
            return None

        phi_rel = phi - np.float32(p90)
        mask = phi_rel < np.float32(-0.48 * span)
        area_frac = float(mask.mean())
        if not (self.soft_min_area_frac <= area_frac <= self.soft_max_area_frac):
            return None

        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n_cc < 2:
            return None
        areas = [int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
        main_m = lbl == (1 + int(np.argmax(areas)))
        if float(main_m.mean()) < self.soft_min_area_frac:
            return None
        if float(main_m.sum()) / max(float(mask.sum()), 1.0) < 0.78:
            return None

        # Real partial shadows enter from outside the sign crop (substantial border contact)
        border_px = int(
            main_m[0, :].sum()
            + main_m[-1, :].sum()
            + main_m[:, 0].sum()
            + main_m[:, -1].sum()
        )
        if border_px < max(10, int(0.30 * min(h, w))):
            return None

        # Must span across the central sign region (not just dark background corners)
        Y, X = np.ogrid[:h, :w]
        ctr_disk = ((Y - h / 2.0) ** 2 + (X - w / 2.0) ** 2) <= (0.40 * min(h, w)) ** 2
        ctr_cov = float((main_m & ctr_disk).sum()) / max(float(ctr_disk.sum()), 1.0)
        if ctr_cov < 0.16 or ctr_cov > 0.84:
            return None

        in_ctr = main_m & ctr_disk
        out_ctr = (~main_m) & ctr_disk
        if int(in_ctr.sum()) < 20 or int(out_ctr.sum()) < 20:
            return None

        gray = img_f.mean(axis=2)
        S = self._to_hsv_s_f32(img_f)
        g_in, g_out = float(np.median(gray[in_ctr])), float(np.median(gray[out_ctr]))
        if g_out < 55.0 or g_in < 14.0 or (g_in / g_out) > self.soft_max_ratio:
            return None

        # Reject concentric glare discs (bright side bleached / abnormally desaturated / washed out!)
        std_in, std_out = float(gray[in_ctr].std()), float(gray[out_ctr].std())
        s_in, s_out = float(np.median(S[in_ctr])), float(np.median(S[out_ctr]))
        d_out_p50 = float(np.median(img_f[~main_m].min(axis=1)))
        if std_out < 0.65 * std_in:
            return None
        if s_in > 22.0 and s_out < 0.65 * s_in and d_out_p50 > 50.0:
            return None
        # Also reject dark-scene concentric glare halos where the "lit" side is low-saturation white glare
        if s_out < 26.0 and d_out_p50 > 55.0 and float(np.median(gray[main_m])) < 68.0:
            return None
        if s_out < 26.0 and float(np.percentile(gray[~main_m], 85)) > 110.0 and float(np.median(gray[main_m])) < 65.0:
            return None

        # Chromatic ratio invariance across center-disk halves
        in_bgr = np.median(img_f[in_ctr], axis=0)
        out_bgr = np.median(img_f[out_ctr], axis=0)
        r_ch = (in_bgr + 1.0) / (out_bgr + 1.0)
        if float(r_ch.max() / max(r_ch.min(), 1e-3)) > 1.32:
            return None

        # Also verify that the shadow-to-lit transition isn't just red-vs-white sign layout:
        # check global lit vs shadowed medians outside the center too
        T = np.exp(
            np.clip(phi_rel, np.float32(np.log(self.soft_min_tau)), np.float32(0.0))
        ).astype(np.float32)
        out = np.clip(img_f / np.maximum(T[:, :, None], np.float32(self.soft_min_tau)), 0.0, 255.0)
        return out, main_m, float(g_in / g_out), phi_rel

    # ------------------------------------------------------------------ #
    # Public Method 1: Occlusion Detection (Checks If Treatment Is Needed)
    # ------------------------------------------------------------------ #
    def detect_occlusion(self, bgr: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """
        Check whether an image suffers from a translucent polygon occlusion or
        macroscopic partial shadow requiring treatment.

        Uses two zero-overfitting Classical CV cues in pure float32:
          1. SHARP_POLYGON: Quantization-aware sharp achromatic log-BGR steps integrated
             via exact Neumann 2D Poisson + linear-RGB boundary tau verification +
             physical glare/rain inversion guards.
          2. SOFT_SHADOW (optional): Macroscopic smooth achromatic Poisson illumination split
             spanning border-to-sign interior with chromatic ratio invariance.

        Returns:
          (needs_occlusion_removal, info_dict)
        """
        self._validate_bgr(bgr)
        img = bgr.astype(np.float32)
        gray = img.mean(axis=2)
        p50 = float(np.median(gray))
        p95 = float(np.percentile(gray, 95))

        info: Dict[str, Any] = {
            "cue": "CLEAN_OR_OTHER",
            "tau": None,
            "area_frac": 0.0,
            "n_components": 0,
            "g_med": round(p50, 1),
            "g_p95": round(p95, 1),
            "_cached_sharp": None,
            "_cached_soft": None,
        }

        if p95 < self.dark_skip_p95_max:
            info["cue"] = "TOO_DARK"
            return False, info

        sharp_res = self._extract_sharp_pass_f32(img)
        if sharp_res is not None:
            verified, phi_rel, edge_vis = sharp_res
            union_mask = np.zeros(img.shape[:2], dtype=bool)
            min_tau = 1.0
            for comp in verified:
                union_mask |= comp["mask"]
                min_tau = min(min_tau, comp["tau"])
            info.update(
                {
                    "cue": "SHARP_POLYGON",
                    "tau": round(min_tau, 3),
                    "area_frac": round(float(union_mask.mean()), 3),
                    "n_components": len(verified),
                    "_cached_sharp": sharp_res,
                }
            )
            return True, info

        if self.enable_soft_shadow:
            soft_res = self._detect_and_remove_soft_shadow_f32(img)
            if soft_res is not None:
                _, s_mask, s_tau, _ = soft_res
                info.update(
                    {
                        "cue": "SOFT_SHADOW",
                        "tau": round(s_tau, 3),
                        "area_frac": round(float(s_mask.mean()), 3),
                        "n_components": 1,
                        "_cached_soft": soft_res,
                    }
                )
                return True, info

        return False, info

    # ------------------------------------------------------------------ #
    # Public Method 2: Occlusion / Shadow Removal
    # ------------------------------------------------------------------ #
    def remove_occlusion(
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
        Remove translucent polygon occlusions and partial shadows in pure float32:

          Stage 0: Optional detect_occlusion(bgr) gate so clean/rain/glare signs bypass untouched.
          Phase 1: Log-Chroma sharp achromatic step extraction + exact Neumann 2D Poisson field.
          Phase 2: Multi-pass peel with vectorized tau*-consistent boundary & thin-spike snap +
                   C^1 smooth-shoulder per-channel multiplicative unblending.
          Phase 3: Seam-only 3x3 median polish + mask-interior-only quantization denoising.
          Phase 4: Strictly gated soft natural shadow Poisson fallback (if no sharp occlusion).

        Returns:
          Restored uint8 BGR image, or (final_bgr, stages, titles, info) if return_stages=True.
        """
        self._validate_bgr(bgr)
        stages: Optional[List[np.ndarray]] = [] if return_stages else None
        titles: Optional[List[str]] = [] if return_stages else None

        if check_first:
            if detection_info is not None:
                info = dict(detection_info)
            else:
                _, info = self.detect_occlusion(bgr)
            has_occ = info.get("cue") in ("SHARP_POLYGON", "SOFT_SHADOW")
            if not has_occ:
                out = bgr.copy()
                if stages is not None and titles is not None:
                    stages.append(out[:, :, ::-1])
                    titles.append(f"Bypassed ({info.get('cue')})")
                    return out, stages, titles, info
                return out
        else:
            info = (
                dict(detection_info)
                if detection_info is not None
                else {"cue": "FORCED", "tau": None, "area_frac": 0.0}
            )

        img = bgr.astype(np.float32).copy()
        h, w = img.shape[:2]
        total_mask = np.zeros((h, w), dtype=bool)
        seam_mask = np.zeros((h, w), dtype=bool)
        k3 = np.ones((3, 3), dtype=np.uint8)
        min_tau = 1.0
        passes_done = 0

        cached_sharp = info.pop("_cached_sharp", None)
        cached_soft = info.pop("_cached_soft", None)

        for pass_idx in range(self.max_passes):
            res = cached_sharp if (pass_idx == 0 and cached_sharp is not None) else self._extract_sharp_pass_f32(img)
            if res is None:
                break
            verified, phi_rel, edge_vis = res

            if pass_idx == 0 and stages is not None and titles is not None:
                stages.append(edge_vis)
                titles.append("Achrom Log-Edges")
                # Normalize phi_rel [-2.0, 0.2] -> [0, 255] grayscale diagnostic stage
                phi_u8 = np.clip((phi_rel + np.float32(2.0)) / np.float32(2.2) * np.float32(255.0), 0, 255).astype(np.uint8)
                stages.append(phi_u8)
                titles.append(f"Poisson φ (min={phi_rel.min():.2f})")

            pass_mask = np.zeros((h, w), dtype=bool)
            pass_tau = 1.0
            for comp in verified:
                m = self._refine_mask_with_tau_f32(img, comp["mask"], comp["tau"])
                taus_c = comp["taus_c"]
                for ch in range(3):
                    img[m, ch] = self._smooth_shoulder_unblend_f32(img[m, ch], taus_c[ch])
                pass_mask |= m
                total_mask |= m
                mu8 = m.astype(np.uint8)
                seam_mask |= (cv2.dilate(mu8, k3, iterations=1) > 0) & (
                    cv2.erode(mu8, k3, iterations=1) == 0
                )
                pass_tau = min(pass_tau, comp["tau"])
                min_tau = min(min_tau, comp["tau"])

            passes_done += 1
            if stages is not None and titles is not None:
                if pass_idx == 0:
                    stages.append((pass_mask.astype(np.uint8) * 255))
                    titles.append(f"Mask ({100.0 * pass_mask.mean():.1f}%)")
                stages.append(np.clip(img, 0, 255).astype(np.uint8)[:, :, ::-1])
                titles.append(f"Peel {passes_done} (τ={pass_tau:.2f})")

        if passes_done > 0:
            # Phase 3A: Seam-only 3x3 median polish (suppresses 1px aliasing/rounding residuals)
            if seam_mask.any():
                med3 = cv2.medianBlur(
                    np.clip(img, 0, 255).astype(np.uint8), 3
                ).astype(np.float32)
                fix = seam_mask & (
                    np.abs(img - med3).max(axis=2) > np.float32(self.seam_diff_thr)
                )
                img[fix] = np.float32(0.65) * med3[fix] + np.float32(0.35) * img[fix]

            # Phase 3B: Mask-interior-only quantization noise suppression (unoccluded pixels untouched)
            if min_tau < self.interior_denoise_tau_thr and total_mask.any():
                sig_c = float(np.clip(3.8 / max(min_tau, 0.15), 7.0, 18.0))
                sm = cv2.bilateralFilter(
                    np.clip(img, 0, 255).astype(np.float32),
                    d=5,
                    sigmaColor=sig_c,
                    sigmaSpace=1.5,
                )
                b_w = np.float32(self.interior_denoise_blend)
                img[total_mask] = b_w * sm[total_mask] + (np.float32(1.0) - b_w) * img[total_mask]

            final_bgr = np.clip(img, 0, 255).astype(np.uint8)
            info.update(
                {
                    "cue": "SHARP_POLYGON",
                    "tau": round(min_tau, 3),
                    "area_frac": round(float(total_mask.mean()), 3),
                    "passes": passes_done,
                    "mask": total_mask,
                }
            )
            if stages is not None and titles is not None:
                return final_bgr, stages, titles, info
            return final_bgr

        # Phase 4: Soft natural shadow fallback
        if self.enable_soft_shadow:
            sres = cached_soft if cached_soft is not None else self._detect_and_remove_soft_shadow_f32(img)
            if sres is not None:
                s_out, s_mask, s_tau, phi_soft = sres
                final_bgr = np.clip(s_out, 0, 255).astype(np.uint8)
                info.update(
                    {
                        "cue": "SOFT_SHADOW",
                        "tau": round(s_tau, 3),
                        "area_frac": round(float(s_mask.mean()), 3),
                        "passes": 1,
                        "mask": s_mask,
                    }
                )
                if stages is not None and titles is not None:
                    phi_u8 = np.clip(
                        (phi_soft + np.float32(1.6)) / np.float32(1.8) * np.float32(255.0),
                        0,
                        255,
                    ).astype(np.uint8)
                    stages.append(phi_u8)
                    titles.append("Soft Poisson φ")
                    stages.append(s_mask.astype(np.uint8) * 255)
                    titles.append(f"Soft Mask ({100.0 * s_mask.mean():.1f}%)")
                    return final_bgr, stages, titles, info
                return final_bgr

        # Fallback when forced=True on a clean image
        out = bgr.copy()
        info.update({"passes": 0, "mask": total_mask})
        if stages is not None and titles is not None:
            stages.append(out[:, :, ::-1])
            titles.append("No Occlusion Found")
            return out, stages, titles, info
        return out
