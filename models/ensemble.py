"""Multi-view Classical Ensemble (HGB + LogReg) with {0 vs 1} Digit01 Helper Specialist."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from features.digit01 import Digit01Extractor
from .base import Classifier
from .config import SEED

DEFAULT_ENSEMBLE_FEATURES = ("hog", "hog_center", "sift", "digit01")


def _default_slices():
    """Column slices for concatenated [hog(1764), hog_center(1764), sift(64), digit01(2456)]."""
    return {
        "hog": slice(0, 1764),
        "hog_center": slice(1764, 3528),
        "sift": slice(3528, 3592),
        "digit01": slice(3592, 6048),
    }


def _block_l2_digit01(X_dig, weights=(1.0, 1.0, 0.75, 0.50)):
    sl = Digit01Extractor.COMPONENT_SLICES
    return np.hstack([
        normalize(X_dig[:, sl["hog_left_fine"]], norm="l2") * weights[0],
        normalize(X_dig[:, sl["hog_left_signed"]], norm="l2") * weights[1],
        normalize(X_dig[:, sl["lbp"]], norm="l2") * weights[2],
        normalize(X_dig[:, sl["proj"]], norm="l2") * weights[3],
    ]).astype(np.float32)


class EnsembleHelperClassifier(Classifier):
    """
    Two-level 100% classical ML classifier:
      - Stage 1 (5-class): 0.50 * HGB(hog + sift) + 0.50 * LogReg(l2(hog) + l2(hog_center))
      - Stage 2 ({0 vs 1} helper on predicted 0/1 rows):
            0.65 * HGB(digit01) + 0.35 * LogReg(block_l2(digit01))
    """

    name = "ensemble"
    title = "Ensemble (HGB+LR + Digit01 Helper)"

    def __init__(
        self,
        s1_hgb_weight=0.50,
        helper_hgb_weight=0.65,
        helper_blend_weight=1.00,
        max_bins=128,
        seed=SEED,
        view_slices=None,
    ):
        self.s1_hgb_weight = float(s1_hgb_weight)
        self.helper_hgb_weight = float(helper_hgb_weight)
        self.helper_blend_weight = float(helper_blend_weight)
        self.max_bins = int(max_bins)
        self.seed = int(seed)
        self.view_slices = dict(view_slices) if view_slices is not None else _default_slices()

    def build(self):
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.07,
            l2_regularization=1.0,
            max_bins=self.max_bins,
            early_stopping=False,
            class_weight="balanced",
            random_state=self.seed,
        )

    def _s1_hgb_features(self, X):
        return np.hstack([X[:, self.view_slices["hog"]], X[:, self.view_slices["sift"]]])

    def _s1_lr_features(self, X):
        return np.hstack([
            normalize(X[:, self.view_slices["hog"]], norm="l2"),
            normalize(X[:, self.view_slices["hog_center"]], norm="l2"),
        ]).astype(np.float32)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int32)

        # Stage 1: HGB on [hog, sift] + LogReg on block-L2 [hog, hog_center]
        self.s1_hgb = self.build().fit(self._s1_hgb_features(X), y)
        self.s1_lr = LogisticRegression(
            C=10.0, max_iter=1000, class_weight="balanced", random_state=self.seed
        ).fit(self._s1_lr_features(X), y)

        # Stage 2: Dedicated {0 vs 1} Helper Specialist trained on class {0, 1} rows only
        m01 = np.isin(y, (0, 1))
        if np.any(m01) and len(np.unique(y[m01])) == 2:
            X_dig = X[m01, self.view_slices["digit01"]]
            y_01 = y[m01]
            self.helper_hgb = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.07,
                l2_regularization=1.0,
                max_bins=self.max_bins,
                early_stopping=False,
                class_weight="balanced",
                random_state=self.seed,
            ).fit(X_dig, y_01)
            self.helper_lr = LogisticRegression(
                C=10.0, max_iter=1000, class_weight="balanced", random_state=self.seed
            ).fit(_block_l2_digit01(X_dig), y_01)
        else:
            self.helper_hgb = None
            self.helper_lr = None
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        w1 = self.s1_hgb_weight
        p_s1 = w1 * self.s1_hgb.predict_proba(self._s1_hgb_features(X)) + (
            1.0 - w1
        ) * self.s1_lr.predict_proba(self._s1_lr_features(X))

        if self.helper_hgb is None or self.helper_lr is None or self.helper_blend_weight <= 0.0:
            return p_s1

        out = p_s1.copy()
        pred = p_s1.argmax(axis=1)
        trig = np.isin(pred, (0, 1))
        if not np.any(trig):
            return out

        X_dig_t = X[trig, self.view_slices["digit01"]]
        wh = self.helper_hgb_weight
        p_help = wh * self.helper_hgb.predict_proba(X_dig_t) + (
            1.0 - wh
        ) * self.helper_lr.predict_proba(_block_l2_digit01(X_dig_t))

        s1_01 = out[trig][:, [0, 1]]
        mass_01 = s1_01.sum(axis=1, keepdims=True)
        p01_s1 = s1_01 / np.maximum(mass_01, 1e-12)
        wb = self.helper_blend_weight
        mix_01 = (1.0 - wb) * p01_s1 + wb * p_help
        out[trig, 0] = mass_01[:, 0] * mix_01[:, 0]
        out[trig, 1] = mass_01[:, 0] * mix_01[:, 1]
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
