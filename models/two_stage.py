"""Two-stage wrapper: any Classifier plus a dedicated crop specialist for trigger classes."""
import numpy as np

from .base import Classifier


class TwoStageClassifier(Classifier):
    """
    Wraps a 5-class base classifier. predict() first classifies normally; rows
    predicted as a trigger class (0 or 1) are re-classified from their crop
    features using `specialist` (or `base` if no specialist was supplied).
    No crop available -> the first prediction stands. A second answer outside the
    trigger classes is ignored, so the first prediction stands then as well.
    """

    def __init__(self, base, trigger=(0, 1), specialist=None):
        self.base = base
        self.trigger = tuple(trigger)
        self.specialist = specialist
        self.name = f"{base.name}_2stage"
        self.title = f"{base.title} + 2-stage"

    def build(self):
        return self.base.build()

    def fit(self, X, y):
        self.base.fit(X, y)          # skip this if base is already fitted
        return self

    def fit_specialist(self, X_crops, y_crops):
        """Train a dedicated Stage-2 specialist on cropped trigger-class samples."""
        self.specialist = type(self.base)().fit(X_crops, y_crops)
        return self

    def predict(self, X, crop_features=None):
        """crop_features(idx) -> (sub_idx, X2): features of the crops that exist for rows idx."""
        pred = np.array(self.base.predict(X))
        if crop_features is None:
            return pred
        idx = np.flatnonzero(np.isin(pred, self.trigger))
        if idx.size == 0:
            return pred
        sub_idx, X2 = crop_features(idx)
        if len(sub_idx) == 0:
            return pred
        clf2 = self.specialist if self.specialist is not None else self.base
        pred2 = np.asarray(clf2.predict(X2))
        keep = np.isin(pred2, self.trigger)
        pred[np.asarray(sub_idx)[keep]] = pred2[keep]
        return pred
