"""Multi-view Calibrated Classical Ensemble (HGB + All-View LR + Digit01 Specialist)."""
from __future__ import annotations

import gc
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from features.center_robust import CenterRobustExtractor
from features.digit01 import Digit01Extractor
from features.digit01_w2 import Digit01Wave2Extractor
from .base import Classifier
from .config import SEED

DEFAULT_ENSEMBLE_FEATURES: Tuple[str, ...] = (
    "hog",
    "hog_center",
    "rootsift128",
    "digit01",
    "color_spatial",
    "center_robust",
    "digit01_w2",
)


def _default_slices() -> Dict[str, slice]:
    """Column slices for the 8,132-D production feature concatenation."""
    return {
        "hog": slice(0, 1764),
        "hog_center": slice(1764, 3528),
        "rootsift128": slice(3528, 3656),
        "digit01": slice(3656, 6112),
        "color_spatial": slice(6112, 6344),
        "center_robust": slice(6344, 7312),
        "digit01_w2": slice(7312, 8132),
    }


def _block_l2_digit01(
    X_dig: np.ndarray, weights: Tuple[float, float, float, float] = (1.0, 1.0, 0.75, 0.50)
) -> np.ndarray:
    sl = Digit01Extractor.COMPONENT_SLICES
    return np.hstack([
        normalize(X_dig[:, sl["hog_left_fine"]], norm="l2") * np.float32(weights[0]),
        normalize(X_dig[:, sl["hog_left_signed"]], norm="l2") * np.float32(weights[1]),
        normalize(X_dig[:, sl["lbp"]], norm="l2") * np.float32(weights[2]),
        normalize(X_dig[:, sl["proj"]], norm="l2") * np.float32(weights[3]),
    ]).astype(np.float32)


def _temp_scale(probs: np.ndarray, temp: float) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    if temp != 1.0:
        p = p ** (1.0 / float(temp))
    return p / p.sum(axis=1, keepdims=True)


def _geom_blend(probs_weights: Sequence[Tuple[np.ndarray, float]]) -> np.ndarray:
    log_p = np.zeros_like(probs_weights[0][0], dtype=np.float64)
    w_sum = 0.0
    for p, w in probs_weights:
        if w <= 0.0:
            continue
        log_p += float(w) * np.log(np.clip(p, 1e-12, 1.0))
        w_sum += float(w)
    if w_sum > 0.0:
        log_p /= w_sum
    log_p -= log_p.max(axis=1, keepdims=True)
    out = np.exp(log_p)
    return out / out.sum(axis=1, keepdims=True)


class EnsembleHelperClassifier(Classifier):
    """
    Two-level 100% classical ML classifier with calibrated log-probability fusion:
      - Stage 1 (multi-class, geometric blend):
          * 0.40 * TempScaled(HGB([hog, rootsift128, color_spatial, center_robust]), T=1.5)
          * 0.60 * LogReg(C=5.0, block-L2 all views)
      - Stage 2 (Digit01 specialist on predicted `helper_classes` rows, default (0, 1)):
          * 0.60 * HGB(digit01 + clahe_su + diag) + 0.40 * LogReg(block_l2(digit01 + digit01_w2))
    """

    name = "ensemble"
    title = "Calibrated Ensemble (HGB + All-View LR + Digit01 Helper)"

    def __init__(
        self,
        s1_hgb_weight: float = 0.40,
        s1_hgb_temp: float = 1.5,
        s1_lr_C: float = 5.0,
        helper_hgb_weight: float = 0.60,
        helper_blend_weight: float = 1.00,
        helper_lr_cw: Optional[str] = "balanced",
        max_bins: int = 128,
        seed: int = SEED,
        view_slices: Optional[Dict[str, slice]] = None,
        helper_classes: Sequence[int] = (0, 1),
    ) -> None:
        self.s1_hgb_weight = float(s1_hgb_weight)
        self.s1_hgb_temp = float(s1_hgb_temp)
        self.s1_lr_C = float(s1_lr_C)
        self.helper_hgb_weight = float(helper_hgb_weight)
        self.helper_blend_weight = float(helper_blend_weight)
        self.helper_lr_cw = helper_lr_cw
        self.max_bins = int(max_bins)
        self.seed = int(seed)
        self.view_slices = dict(view_slices) if view_slices is not None else _default_slices()
        self.helper_classes = tuple(sorted({int(c) for c in helper_classes}))

    def build(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.07,
            l2_regularization=1.0,
            max_bins=self.max_bins,
            early_stopping=False,
            class_weight="balanced",
            random_state=self.seed,
        )

    def _s1_hgb_features(self, X: np.ndarray) -> np.ndarray:
        vs = self.view_slices
        sift_key = "rootsift128" if "rootsift128" in vs else "sift"
        parts = [
            np.asarray(X[:, vs["hog"]], dtype=np.float32),
            np.asarray(X[:, vs[sift_key]], dtype=np.float32),
        ]
        if "color_spatial" in vs:
            parts.append(np.asarray(X[:, vs["color_spatial"]], dtype=np.float32))
        if "center_robust" in vs:
            parts.append(np.asarray(X[:, vs["center_robust"]], dtype=np.float32))
        return np.hstack(parts).astype(np.float32)

    def _s1_lr_features(self, X: np.ndarray) -> np.ndarray:
        vs = self.view_slices
        parts = [
            normalize(np.asarray(X[:, vs["hog"]], dtype=np.float32), norm="l2"),
            normalize(np.asarray(X[:, vs["hog_center"]], dtype=np.float32), norm="l2"),
        ]
        if "color_spatial" in vs:
            parts.append(normalize(np.asarray(X[:, vs["color_spatial"]], dtype=np.float32), norm="l2"))
        if "center_robust" in vs:
            cr = np.asarray(X[:, vs["center_robust"]], dtype=np.float32)
            cs = CenterRobustExtractor.COMPONENT_SLICES
            parts.extend([
                normalize(cr[:, cs["lbp_c48"]], norm="l2"),
                normalize(cr[:, cs["hog_s48"]], norm="l2"),
                normalize(cr[:, cs["hog_chr48"]], norm="l2"),
            ])
        if "digit01_w2" in vs:
            dw2 = np.asarray(X[:, vs["digit01_w2"]], dtype=np.float32)
            ds = Digit01Wave2Extractor.COMPONENT_SLICES
            parts.append(normalize(dw2[:, ds["clahe_s"]], norm="l2"))
        sift_key = "rootsift128" if "rootsift128" in vs else ("sift" if "sift" in vs else None)
        if sift_key is not None:
            parts.append(normalize(np.asarray(X[:, vs[sift_key]], dtype=np.float32), norm="l2") * np.float32(0.5))
        if "digit01" in vs:
            parts.append(_block_l2_digit01(np.asarray(X[:, vs["digit01"]], dtype=np.float32)))
        return np.hstack(parts).astype(np.float32)

    def _helper_hgb_features(self, X_sub: np.ndarray) -> np.ndarray:
        vs = self.view_slices
        parts = [np.asarray(X_sub[:, vs["digit01"]], dtype=np.float32)]
        if "digit01_w2" in vs:
            dw2 = np.asarray(X_sub[:, vs["digit01_w2"]], dtype=np.float32)
            ds = Digit01Wave2Extractor.COMPONENT_SLICES
            parts.extend([dw2[:, 0:648], dw2[:, ds["diag"]]])
        return np.hstack(parts).astype(np.float32)

    def _helper_lr_features(self, X_sub: np.ndarray, w: float = 0.75) -> np.ndarray:
        vs = self.view_slices
        parts = [_block_l2_digit01(np.asarray(X_sub[:, vs["digit01"]], dtype=np.float32))]
        if "digit01_w2" in vs:
            dw2 = np.asarray(X_sub[:, vs["digit01_w2"]], dtype=np.float32)
            ds = Digit01Wave2Extractor.COMPONENT_SLICES
            wf = np.float32(w)
            parts.extend([
                normalize(dw2[:, 0:648], norm="l2") * wf,
                normalize(dw2[:, ds["gabor"]], norm="l2") * wf,
                normalize(dw2[:, ds["diag"]], norm="l2") * wf,
            ])
        return np.hstack(parts).astype(np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleHelperClassifier":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)
        self.classes_ = np.unique(y)

        # Stage 1: fit sequentially and free each temporary matrix to keep peak RAM low
        X_hgb = self._s1_hgb_features(X)
        self.s1_hgb = self.build().fit(X_hgb, y)
        del X_hgb
        gc.collect()

        X_lr = self._s1_lr_features(X)
        self.s1_lr = LogisticRegression(
            C=self.s1_lr_C, max_iter=1000, class_weight="balanced", random_state=self.seed
        ).fit(X_lr, y)
        del X_lr
        gc.collect()

        # Stage 2: Dedicated Digit01 specialist trained on `helper_classes` (default {0, 1})
        helper_cls = tuple(sorted({int(c) for c in getattr(self, "helper_classes", (0, 1))}))
        m_help = np.isin(y, helper_cls)
        present = tuple(int(c) for c in np.unique(y[m_help])) if np.any(m_help) else ()
        if len(present) >= 2:
            X_sub = np.asarray(X[m_help], dtype=np.float32)
            y_help = y[m_help]
            self._fitted_helper_classes = present

            X_hhgb = self._helper_hgb_features(X_sub)
            self.helper_hgb = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.07,
                l2_regularization=1.0,
                max_bins=self.max_bins,
                early_stopping=False,
                class_weight="balanced",
                random_state=self.seed,
            ).fit(X_hhgb, y_help)
            del X_hhgb
            gc.collect()

            X_hlr = self._helper_lr_features(X_sub)
            self.helper_lr = LogisticRegression(
                C=10.0,
                max_iter=1000,
                class_weight=getattr(self, "helper_lr_cw", "balanced"),
                random_state=self.seed,
            ).fit(X_hlr, y_help)
            del X_hlr, X_sub
            gc.collect()
        else:
            self._fitted_helper_classes = ()
            self.helper_hgb = None
            self.helper_lr = None
        return self

    def _predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        p_hgb = _temp_scale(
            self.s1_hgb.predict_proba(self._s1_hgb_features(X)),
            getattr(self, "s1_hgb_temp", 1.5),
        )
        p_lr = self.s1_lr.predict_proba(self._s1_lr_features(X))
        w1 = self.s1_hgb_weight
        p_s1 = _geom_blend([(p_hgb, w1), (p_lr, 1.0 - w1)])

        if self.helper_hgb is None or self.helper_lr is None or self.helper_blend_weight <= 0.0:
            return p_s1

        s1_classes = np.asarray(self.s1_hgb.classes_, dtype=np.int32)
        s1_col = {int(c): idx for idx, c in enumerate(s1_classes)}
        help_col = {int(c): idx for idx, c in enumerate(self.helper_hgb.classes_)}
        helper_cls = tuple(
            int(c)
            for c in getattr(self, "_fitted_helper_classes", getattr(self, "helper_classes", (0, 1)))
        )
        active_cls = [c for c in helper_cls if c in s1_col and c in help_col]
        if len(active_cls) < 2:
            return p_s1

        s1_idx = [s1_col[c] for c in active_cls]
        help_idx = [help_col[c] for c in active_cls]
        lr_col = {int(c): idx for idx, c in enumerate(self.helper_lr.classes_)}
        lr_idx = [lr_col[c] for c in active_cls]

        out = p_s1.copy()
        pred_labels = s1_classes[p_s1.argmax(axis=1)]
        trig = np.isin(pred_labels, active_cls)
        if not np.any(trig):
            return out

        X_sub_t = X[trig]
        wh = self.helper_hgb_weight
        p_help = wh * self.helper_hgb.predict_proba(self._helper_hgb_features(X_sub_t))[:, help_idx] + (
            1.0 - wh
        ) * self.helper_lr.predict_proba(self._helper_lr_features(X_sub_t))[:, lr_idx]

        s1_sub = out[np.ix_(trig, s1_idx)]
        mass = s1_sub.sum(axis=1, keepdims=True)
        p_sub_s1 = s1_sub / np.maximum(mass, 1e-12)
        wb = self.helper_blend_weight
        mix = (1.0 - wb) * p_sub_s1 + wb * p_help
        out[np.ix_(trig, s1_idx)] = mass * mix
        return out

    def predict_proba(self, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
        n = len(X)
        if n == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float64)
        if n <= batch_size:
            return self._predict_proba_batch(np.asarray(X, dtype=np.float32))
        chunks = [
            self._predict_proba_batch(np.asarray(X[s : s + batch_size], dtype=np.float32))
            for s in range(0, n, batch_size)
        ]
        return np.vstack(chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        classes = np.asarray(self.s1_hgb.classes_, dtype=np.int32)
        return classes[self.predict_proba(X).argmax(axis=1)]
