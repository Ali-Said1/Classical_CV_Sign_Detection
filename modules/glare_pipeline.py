# glare_pipeline.py
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, Union, List
import numpy as np
import cv2
import matplotlib.pyplot as plt

try:
    from scipy.fft import dctn, idctn
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

try:
    from skimage.filters import threshold_multiotsu
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


@dataclass
class PreprocessResult:
    """Container for intermediate and final image outputs of the glare removal pipeline."""
    L: np.ndarray
    flat: np.ndarray
    edge_map: np.ndarray
    detail: np.ndarray
    scaled_u8: np.ndarray
    contrast: np.ndarray
    final_img: np.ndarray
    info: Dict[str, Any] = field(default_factory=dict)


class GlareRemover:
    """
    Image preprocessing pipeline for glare / overexposed traffic sign crops:
      1. 5x5 selective crosshair despiking + exact 5-pixel '+' flare center detection.
      2. Regime classification:
         - Clean high-contrast images are left untouched (preserving natural dynamic range).
         - Bright washed-out glare images use Log-Headroom H(L) + radial disc leveling +
           bounded terrace step Poisson reconstruction + drift normalization.
         - Images with localized flare discs on dark or high-contrast backgrounds use
           localized radial disc & isolated terrace step removal in L-space without washing
           out sign strokes.
      3. Gentle bilateral smoothing, CLAHE, partial padding, and resize.
    """

    # Class-level defaults for backward-compatible unpickling of older .joblib models
    T: float = 6.0
    T_max: float = 80.0
    l_floor: int = 150
    regime_frac: float = 0.6
    use_layers: bool = True
    k_max: int = 5
    min_gap: int = 10
    min_frac: float = 0.02
    drift_sigma: float = 8.0
    gain: float = 65.0
    smooth_mode: str = "bilateral"
    sigma_color: float = 8.0
    pad_frac: float = 0.5
    size: Tuple[int, int] = (64, 64)
    interp: int = cv2.INTER_LINEAR
    use_clahe: bool = True
    clip_limit: float = 1.8
    tile_grid_size: Tuple[int, int] = (3, 3)
    use_sharpen: bool = False
    sharp_amount: float = 0.8
    sharp_sigma: float = 1.0
    med_floor: float = 145.0
    p5_floor: float = 55.0
    max_glare_std: float = 46.0
    flat_frac_min: float = 0.5
    min_len_frac: float = 2.0
    method: str = "log_poisson"
    headroom_s0: float = 65.0
    step_T_H: float = 0.31
    step_T_H_max: float = 0.90
    iso_step_L: float = 7.5

    def __init__(
        self,
        # Step removal parameters
        T: float = 6.0,
        T_max: float = 80.0,
        l_floor: int = 150,
        regime_frac: float = 0.6,
        use_layers: bool = True,
        k_max: int = 5,
        min_gap: int = 10,
        min_frac: float = 0.02,
        # Normalization & smoothing parameters
        drift_sigma: float = 8.0,
        gain: float = 65.0,
        smooth_mode: str = "bilateral",
        sigma_color: float = 8.0,
        # Geometry & contrast parameters
        pad_frac: float = 0.5,
        size: Tuple[int, int] = (64, 64),
        interp: int = cv2.INTER_LINEAR,
        use_clahe: bool = True,
        clip_limit: float = 1.8,
        tile_grid_size: Tuple[int, int] = (3, 3),
        use_sharpen: bool = False,
        sharp_amount: float = 0.8,
        sharp_sigma: float = 1.0,
        # Regime & log-headroom parameters
        med_floor: float = 145.0,
        p5_floor: float = 55.0,
        max_glare_std: float = 46.0,
        flat_frac_min: float = 0.5,
        min_len_frac: float = 2.0,
        method: str = "log_poisson",
        headroom_s0: float = 65.0,
        step_T_H: float = 0.31,
        step_T_H_max: float = 0.90,
        iso_step_L: float = 7.5,
        **kwargs: Any,
    ):
        self.T = T
        self.T_max = T_max
        self.l_floor = l_floor
        self.regime_frac = regime_frac
        self.use_layers = use_layers
        self.k_max = k_max
        self.min_gap = min_gap
        self.min_frac = min_frac

        self.drift_sigma = drift_sigma
        self.gain = gain
        self.smooth_mode = smooth_mode
        self.sigma_color = sigma_color

        self.pad_frac = pad_frac
        self.size = size
        self.interp = interp
        self.use_clahe = use_clahe
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.use_sharpen = use_sharpen
        self.sharp_amount = sharp_amount
        self.sharp_sigma = sharp_sigma

        self.med_floor = med_floor
        self.p5_floor = p5_floor
        self.max_glare_std = max_glare_std
        self.flat_frac_min = flat_frac_min
        self.min_len_frac = min_len_frac

        self.method = method
        self.headroom_s0 = headroom_s0
        self.step_T_H = step_T_H
        self.step_T_H_max = step_T_H_max
        self.iso_step_L = iso_step_L
        for k, v in kwargs.items():
            setattr(self, k, v)

    # ---------- Core Static / Helper Methods ----------
    @staticmethod
    def _dct1_matrix(n: int) -> np.ndarray:
        k = np.arange(n, dtype=np.float64)[:, None]
        j = np.arange(n, dtype=np.float64)[None, :]
        mat = np.cos(np.pi * (j + 0.5) * k / n) * np.sqrt(2.0 / n)
        mat[0, :] /= np.sqrt(2.0)
        return mat

    @classmethod
    def poisson_dct(cls, div: np.ndarray) -> np.ndarray:
        """Solves Poisson equation with homogeneous Neumann boundary conditions via 2D DCT-II."""
        h, w = div.shape
        x = np.arange(w)[None, :]
        y = np.arange(h)[:, None]
        denom = (2.0 * np.cos(np.pi * x / w) - 2.0) + (2.0 * np.cos(np.pi * y / h) - 2.0)
        denom[0, 0] = 1.0

        if _HAS_SCIPY:
            D = dctn(div, type=2, norm="ortho")
            U = D / denom
            U[0, 0] = 0.0
            return idctn(U, type=2, norm="ortho").astype(np.float32)

        Ch = cls._dct1_matrix(h)
        Cw = cls._dct1_matrix(w)
        D = Ch @ div.astype(np.float64) @ Cw.T
        U = D / denom
        U[0, 0] = 0.0
        return (Ch.T @ U @ Cw).astype(np.float32)

    @staticmethod
    def detect_plus_centers(L: np.ndarray) -> List[Tuple[int, int]]:
        """
        Detects exact 5-pixel '+' synthetic flare centers (y, x) while rejecting
        false positives on bright vertical/horizontal sign strokes by checking all 8
        perimeter neighbors (4 diagonals at dist sqrt(2) and 4 axial outer tips at dist 2)
        as well as the 5x5 median residual.
        """
        if L.shape[0] < 5 or L.shape[1] < 5:
            return []
        Lf = L.astype(np.float32)
        m5 = cv2.medianBlur(L.astype(np.uint8), 5).astype(np.float32)
        R = np.pad(Lf - m5, 1, mode="constant", constant_values=0.0)
        Lp = np.pad(Lf, 1, mode="edge")

        c = Lp[2:-2, 2:-2]
        u1 = Lp[1:-3, 2:-2]
        d1 = Lp[3:-1, 2:-2]
        l1 = Lp[2:-2, 1:-3]
        r1 = Lp[2:-2, 3:-1]

        ul = Lp[1:-3, 1:-3]
        ur = Lp[1:-3, 3:-1]
        dl = Lp[3:-1, 1:-3]
        dr = Lp[3:-1, 3:-1]

        u2 = Lp[0:-4, 2:-2]
        d2 = Lp[4:, 2:-2]
        l2 = Lp[2:-2, 0:-4]
        r2 = Lp[2:-2, 4:]

        plus = np.stack([c, u1, d1, l1, r1], axis=0)
        diag = np.stack([ul, ur, dl, dr], axis=0)
        tips = np.stack([u2, d2, l2, r2], axis=0)
        ring = np.concatenate([diag, tips], axis=0)

        # 1. Strict 5x5 island check in raw L
        cond_raw = (
            ((plus.max(axis=0) - plus.min(axis=0)) <= 3.5)
            & ((plus.min(axis=0) - ring.max(axis=0)) >= 4.5)
            & ((diag.max(axis=0) - diag.min(axis=0)) <= 26.0)
            & (c >= 165.0)
        )

        # 2. Row/column local-jump check (handles '+' centers straddling a terrace step)
        row_mid_flat = (np.maximum.reduce([l1, c, r1]) - np.minimum.reduce([l1, c, r1])) <= 3.5
        col_mid_flat = (np.maximum.reduce([u1, c, d1]) - np.minimum.reduce([u1, c, d1])) <= 3.5
        jump_top = (u1 - np.maximum(ul, ur)) >= 4.5
        jump_bot = (d1 - np.maximum(dl, dr)) >= 4.5
        jump_lft = (l1 - np.maximum(ul, dl)) >= 4.5
        jump_rgt = (r1 - np.maximum(ur, dr)) >= 4.5
        jump_tips = (
            ((u1 - u2) >= 4.5)
            & ((d1 - d2) >= 4.5)
            & ((l1 - l2) >= 4.5)
            & ((r1 - r2) >= 4.5)
        )
        bg_flat = (np.abs(ul - ur) <= 6.0) & (np.abs(dl - dr) <= 6.0)
        cond_local = (
            (row_mid_flat | col_mid_flat)
            & jump_top
            & jump_bot
            & jump_lft
            & jump_rgt
            & jump_tips
            & bg_flat
            & (c >= 110.0)
        )

        # 3. 5x5 median residual impulse check
        plus_R = np.stack(
            [R[2:-2, 2:-2], R[1:-3, 2:-2], R[3:-1, 2:-2], R[2:-2, 1:-3], R[2:-2, 3:-1]],
            axis=0,
        )
        diag_R = np.stack(
            [R[1:-3, 1:-3], R[1:-3, 3:-1], R[3:-1, 1:-3], R[3:-1, 3:-1]], axis=0
        )
        tips_R = np.stack(
            [R[0:-4, 2:-2], R[4:, 2:-2], R[2:-2, 0:-4], R[2:-2, 4:]], axis=0
        )
        cond_res = (
            (plus_R.min(axis=0) >= 4.5)
            & (diag_R.max(axis=0) <= 2.5)
            & (tips_R.max(axis=0) <= 3.0)
            & (c >= max(115.0, float(np.percentile(Lf, 35))))
        )

        is_cross = cond_raw | cond_local | cond_res
        ys, xs = np.where(is_cross)
        order = np.argsort(-c[ys, xs])
        return [(int(ys[i] + 1), int(xs[i] + 1)) for i in order]

    def _to_headroom(self, L: np.ndarray) -> np.ndarray:
        """
        Piecewise C^1 linear-to-log headroom transform:
          - Linear (L / s0) for L <= 255.5 - s0
          - Log-headroom (-log(255.5 - L)) for L > 255.5 - s0
        Equalizes compressed sign contrast inside bright glare discs.
        """
        s0 = float(self.headroom_s0)
        Lc = np.clip(L.astype(np.float32), 0.0, 254.0)
        cut = 255.5 - s0
        return np.where(
            Lc <= cut,
            Lc / s0,
            cut / s0 + np.log(s0 / (255.5 - Lc)),
        ).astype(np.float32)

    @staticmethod
    def _level_radial_discs(
        H: np.ndarray, centers: List[Tuple[int, int]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Measures and subtracts concentric circular step terraces around detected '+' flare
        centers, returning the leveled H field and a thin seam mask along leveled radii.
        """
        H_out = H.copy()
        h, w = H.shape
        Y, X = np.ogrid[:h, :w]
        seam_mask = np.zeros((h, w), dtype=bool)

        for cy, cx in centers:
            dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
            max_r = int(np.ceil(dist.max()))
            for r in range(4, max_r):
                inside = dist <= (r + 0.35)
                cross_x = inside[:, 1:] != inside[:, :-1]
                cross_y = inside[1:, :] != inside[:-1, :]
                diffs = []
                if cross_x.any():
                    sgn_x = np.where(inside[:, :-1], 1.0, -1.0)[cross_x]
                    diffs.append((H_out[:, :-1][cross_x] - H_out[:, 1:][cross_x]) * sgn_x)
                if cross_y.any():
                    sgn_y = np.where(inside[:-1, :], 1.0, -1.0)[cross_y]
                    diffs.append((H_out[:-1, :][cross_y] - H_out[1:, :][cross_y]) * sgn_y)
                if not diffs:
                    continue
                d_all = np.concatenate(diffs)
                if len(d_all) < 8:
                    continue
                pos_frac = float((d_all > 0.08).mean())
                med_step = float(np.median(d_all[d_all > 0.04])) if (d_all > 0.04).any() else 0.0
                is_mult11 = (r % 11 == 0)
                if (is_mult11 and pos_frac >= 0.35 and med_step >= 0.08) or (
                    pos_frac >= 0.65 and med_step >= 0.16
                ):
                    H_out[inside] -= med_step
                    seam_mask |= np.abs(dist - (r + 0.35)) <= 1.2

        return H_out, seam_mask

    def remove_steps_selective(
        self, L: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Despikes 5-pixel '+' flare crosshairs using a 5x5 median and applies either:
          - Full Log-Headroom + Radial Disc + Bounded Terrace Poisson reconstruction (for
            washed-out low-contrast glare images), or
          - Localized L-space Radial Disc + Terrace Poisson removal (for dark or high-contrast
            images that contain localized synthetic flare discs), or
          - Bypass (for clean high-contrast images).
        """
        Lf = L.astype(np.float32)
        centers = self.detect_plus_centers(Lf)

        # 1. Selective 5x5 median despiking (removes 5-pixel '+' flare center spikes without blurring edges)
        m5 = cv2.medianBlur(L.astype(np.uint8), 5).astype(np.float32)
        Lc = np.where((Lf - m5 > 4.0) & (Lf >= 110.0), m5, Lf)

        p5_L = float(np.percentile(Lc, 5))
        med = float(np.median(Lc))
        std_L = float(Lc.std())

        washed_out = (std_L < self.max_glare_std) and (
            (p5_L >= self.p5_floor and med >= 140.0) or (med >= self.med_floor)
        )
        has_discs = len(centers) > 0
        regime = washed_out or has_discs

        if not regime:
            edge_map = np.zeros(Lf.shape, dtype=bool)
            info = dict(
                regime=False,
                washed_out=False,
                median=med,
                p5_L=p5_L,
                std_L=std_L,
                plus_centers=centers,
                layer_thresholds=np.array([]),
                n_zeroed=0,
            )
            return Lf, edge_map, info

        if washed_out:
            # 2a. Bright washed-out glare regime: Log-Headroom + Radial Disc + Bounded Terrace Step Zeroing
            H = self._to_headroom(Lc)
            H_lev, seam_mask = self._level_radial_discs(H, centers)

            gx = np.zeros_like(H_lev)
            gy = np.zeros_like(H_lev)
            gx[:, :-1] = H_lev[:, 1:] - H_lev[:, :-1]
            gy[:-1, :] = H_lev[1:, :] - H_lev[:-1, :]

            dlx = np.zeros_like(Lc)
            dly = np.zeros_like(Lc)
            dlx[:, :-1] = Lc[:, 1:] - Lc[:, :-1]
            dly[:-1, :] = Lc[1:, :] - Lc[:-1, :]

            iso_x = np.zeros_like(gx, dtype=bool)
            iso_y = np.zeros_like(gy, dtype=bool)
            if Lc.shape[1] >= 4:
                iso_x[:, 1:-2] = (
                    (np.abs(dlx[:, 1:-2]) >= self.iso_step_L)
                    & (np.abs(dlx[:, :-3]) <= 1.5)
                    & (np.abs(dlx[:, 2:-1]) <= 1.5)
                )
            if Lc.shape[0] >= 4:
                iso_y[1:-2, :] = (
                    (np.abs(dly[1:-2, :]) >= self.iso_step_L)
                    & (np.abs(dly[:-3, :]) <= 1.5)
                    & (np.abs(dly[2:-1, :]) <= 1.5)
                )

            flat_nx = np.ones_like(gx, dtype=bool)
            flat_ny = np.ones_like(gy, dtype=bool)
            if Lc.shape[1] >= 4:
                flat_nx[:, 1:-2] = (np.abs(dlx[:, :-3]) <= 3.5) | (np.abs(dlx[:, 2:-1]) <= 3.5)
            if Lc.shape[0] >= 4:
                flat_ny[1:-2, :] = (np.abs(dly[:-3, :]) <= 3.5) | (np.abs(dly[2:-1, :]) <= 3.5)

            zx = (
                (np.abs(gx) > self.step_T_H)
                & (np.abs(gx) < self.step_T_H_max)
                & flat_nx
            ) | iso_x
            zy = (
                (np.abs(gy) > self.step_T_H)
                & (np.abs(gy) < self.step_T_H_max)
                & flat_ny
            ) | iso_y
            zx[:, :-1] |= (seam_mask[:, :-1] | seam_mask[:, 1:]) & (np.abs(gx[:, :-1]) > 0.08)
            zy[:-1, :] |= (seam_mask[:-1, :] | seam_mask[1:, :]) & (np.abs(gy[:-1, :]) > 0.08)

            gx[zx] = 0.0
            gy[zy] = 0.0
            div = gx.copy()
            div[:, 1:] -= gx[:, :-1]
            div += gy
            div[1:, :] -= gy[:-1, :]
            flat = self.poisson_dct(div)
        else:
            # 2b. Localized flare discs on dark or high-contrast sign crops (e.g. Col 1 & Col 3):
            # Level concentric discs and zero out isolated/tangential-flat steps near '+' centers in L-space
            L_lev, seam_mask = self._level_radial_discs(Lc / 65.0, centers)
            L_lev = L_lev * 65.0

            gx = np.zeros_like(L_lev)
            gy = np.zeros_like(L_lev)
            gx[:, :-1] = L_lev[:, 1:] - L_lev[:, :-1]
            gy[:-1, :] = L_lev[1:, :] - L_lev[:-1, :]

            h, w = L_lev.shape
            Y, X = np.ogrid[:h, :w]
            near_disc = np.zeros((h, w), dtype=bool)
            for cy, cx in centers:
                near_disc |= ((Y - cy) ** 2 + (X - cx) ** 2) <= (24 ** 2)

            iso_x = np.zeros_like(gx, dtype=bool)
            iso_y = np.zeros_like(gy, dtype=bool)
            if w >= 4:
                iso_x[:, 1:-2] = (
                    (np.abs(gx[:, 1:-2]) >= 6.5)
                    & (np.abs(gx[:, 1:-2]) <= 36.0)
                    & (np.abs(gx[:, :-3]) <= 1.5)
                    & (np.abs(gx[:, 2:-1]) <= 1.5)
                )
            if h >= 4:
                iso_y[1:-2, :] = (
                    (np.abs(gy[1:-2, :]) >= 6.5)
                    & (np.abs(gy[1:-2, :]) <= 36.0)
                    & (np.abs(gy[:-3, :]) <= 1.5)
                    & (np.abs(gy[2:-1, :]) <= 1.5)
                )

            tang_x = near_disc & (np.abs(gx) >= 6.5) & (np.abs(gx) <= 36.0) & (np.abs(gy) <= 2.0)
            tang_y = near_disc & (np.abs(gy) >= 6.5) & (np.abs(gy) <= 36.0) & (np.abs(gx) <= 2.0)

            zx = iso_x | tang_x
            zy = iso_y | tang_y
            zx[:, :-1] |= (seam_mask[:, :-1] | seam_mask[:, 1:]) & (np.abs(gx[:, :-1]) > 4.0)
            zy[:-1, :] |= (seam_mask[:-1, :] | seam_mask[1:, :]) & (np.abs(gy[:-1, :]) > 4.0)

            gx[zx] = 0.0
            gy[zy] = 0.0
            div = gx.copy()
            div[:, 1:] -= gx[:, :-1]
            div += gy
            div[1:, :] -= gy[:-1, :]
            flat = self.poisson_dct(div) + med

        edge_map = np.zeros(Lf.shape, dtype=bool)
        edge_map[:, :-1] |= zx[:, :-1]
        edge_map[:, 1:] |= zx[:, :-1]
        edge_map[:-1, :] |= zy[:-1, :]
        edge_map[1:, :] |= zy[:-1, :]

        info = dict(
            regime=True,
            washed_out=washed_out,
            median=med,
            p5_L=p5_L,
            std_L=std_L,
            plus_centers=centers,
            layer_thresholds=np.array([]),
            n_zeroed=int(zx.sum() + zy.sum()),
        )
        return flat, edge_map, info

    def _to_uint8(self, flat: np.ndarray, washed_out: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Adaptive drift removal (for washed-out glare) or direct [p2, p98] stretch (for local discs)."""
        if washed_out:
            sigma_d = max(float(self.drift_sigma), 0.45 * min(flat.shape))
            d = flat - cv2.GaussianBlur(flat, (0, 0), sigma_d)
            s = np.percentile(np.abs(d), 92) + 1e-6
            scaled = np.clip(d / s * self.gain + 128.0, 0, 255).astype(np.uint8)
            return d, scaled

        d = flat - float(flat.mean())
        p2, p98 = np.percentile(flat, [2, 98])
        scaled = np.clip((flat - p2) / (p98 - p2 + 1e-6) * 255.0, 0, 255).astype(np.uint8)
        return d, scaled

    # ---------- Geometry helpers ----------
    def _pad_partial(self, im: np.ndarray) -> np.ndarray:
        h, w = im.shape
        extra_w = int(round((h - w) * self.pad_frac)) if h > w else 0
        extra_h = int(round((w - h) * self.pad_frac)) if w > h else 0
        l = extra_w // 2
        r = extra_w - l
        t = extra_h // 2
        b = extra_h - t
        return cv2.copyMakeBorder(im, t, b, l, r, cv2.BORDER_REPLICATE)

    def _unsharp(self, im: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(im, (0, 0), self.sharp_sigma)
        return cv2.addWeighted(im, 1.0 + self.sharp_amount, blur, -self.sharp_amount, 0)

    # ---------- Execution & Visualization ----------
    @staticmethod
    def extract_L_channel(img: Union[str, Path, np.ndarray], is_bgr: bool = True) -> np.ndarray:
        """Loads an image path or array and extracts the CIE LAB L-channel (0-255)."""
        if isinstance(img, (str, Path)):
            bgr = cv2.imread(str(img))
            if bgr is None:
                raise FileNotFoundError(f"Could not read image at {img}")
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            return lab[..., 0]

        if img.ndim == 2:
            return img
        code = cv2.COLOR_BGR2LAB if is_bgr else cv2.COLOR_RGB2LAB
        return cv2.cvtColor(img, code)[..., 0]

    def process(
        self, img: Union[str, Path, np.ndarray], is_bgr: bool = True
    ) -> PreprocessResult:
        """Runs the full glare-removal and normalization pipeline, returning all stages."""
        L = self.extract_L_channel(img, is_bgr=is_bgr)
        flat, edge_map, info = self.remove_steps_selective(L)

        if info["regime"]:
            d, scaled_u8 = self._to_uint8(flat, washed_out=info.get("washed_out", True))
        else:
            # Clean image: preserve natural dynamic range and edges
            d = flat - float(flat.mean())
            scaled_u8 = L.astype(np.uint8)

        if self.smooth_mode == "bilateral":
            # Cap sigmaColor on glared images so subtle 2-4 level inner sign strokes stay sharp
            sig_c = min(float(self.sigma_color), 8.0) if info["regime"] else float(self.sigma_color)
            sm = cv2.bilateralFilter(scaled_u8, d=5, sigmaColor=sig_c, sigmaSpace=2)
        elif self.smooth_mode == "median":
            sm = cv2.medianBlur(scaled_u8, 3)
        else:
            sm = scaled_u8

        if self.use_clahe:
            clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
            contrast = clahe.apply(sm)
        else:
            contrast = sm

        final = cv2.resize(self._pad_partial(contrast), self.size, interpolation=self.interp)
        if self.use_sharpen:
            final = self._unsharp(final)

        return PreprocessResult(
            L=L,
            flat=flat,
            edge_map=edge_map,
            detail=d,
            scaled_u8=scaled_u8,
            contrast=contrast,
            final_img=final,
            info=info,
        )

    def transform(self, img: Union[str, Path, np.ndarray], is_bgr: bool = True) -> np.ndarray:
        """Convenience method that returns only the final preprocessed 64x64 uint8 image."""
        return self.process(img, is_bgr=is_bgr).final_img

    def plot_diagnostics(
        self, result: PreprocessResult, figsize: Tuple[int, int] = (18, 9)
    ) -> None:
        """Plots the 6-panel image preprocessing diagnostic view."""
        fig, ax = plt.subplots(2, 3, figsize=figsize)
        ax = ax.ravel()
        ax[0].imshow(result.L, cmap="gray", vmin=0, vmax=255)
        ax[0].set_title("L before")
        ax[1].imshow(result.edge_map, cmap="gray")
        ax[1].set_title(
            f"zeroed gradients ({result.info['n_zeroed']}), "
            f"regime={result.info.get('regime')}"
        )
        ax[2].imshow(result.detail, cmap="gray")
        ax[2].set_title("detail (drift removed)")
        ax[3].imshow(result.scaled_u8, cmap="gray", vmin=0, vmax=255)
        ax[3].set_title("scaled uint8")
        ax[4].imshow(result.contrast, cmap="gray", vmin=0, vmax=255)
        ax[4].set_title("smooth + CLAHE")
        ax[5].imshow(result.final_img, cmap="gray", vmin=0, vmax=255)
        ax[5].set_title(f"{self.size[0]}x{self.size[1]} (pad_frac={self.pad_frac})")
        for a in ax:
            a.axis("off")
        plt.tight_layout()
        plt.show()
