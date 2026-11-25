"""Two-stage wrapper: any Classifier plus a second look at crops for the trigger classes."""
import numpy as np

from .base import Classifier


class TwoStageClassifier(Classifier):
    """
    Wraps a classifier. predict() first classifies normally; rows
    predicted as a trigger class (0 or 1) are re-classified from their crop features.
    No crop available -> the first prediction stands. A second answer outside the
    trigger classes is ignored, so the first prediction stands then as well.
    """

    def __init__(self, base, trigger=(0, 1)):
        self.base = base
        self.trigger = tuple(trigger)
        self.name = f"{base.name}_2stage"
        self.title = f"{base.title} + 2-stage"

    def build(self):
        return self.base.build()

    def fit(self, X, y):
        self.base.fit(X, y)          # skip this if base is already fitted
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
        pred2 = np.asarray(self.base.predict(X2))
        keep = np.isin(pred2, self.trigger)
        pred[np.asarray(sub_idx)[keep]] = pred2[keep]
        return pred