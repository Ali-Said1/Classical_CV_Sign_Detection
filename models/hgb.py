"""HistGradientBoosting."""
from sklearn.ensemble import HistGradientBoostingClassifier

from .base import Classifier
from .config import SEED, HGB_MAX_ITER, HGB_LEARNING_RATE, HGB_MAX_DEPTH, HGB_CLASS_WEIGHT

class HGBClassifier(Classifier):
    name = "hgb"
    title = "HistGradientBoosting"

    def __init__(self, max_iter=HGB_MAX_ITER, learning_rate=HGB_LEARNING_RATE, 
                 max_depth=HGB_MAX_DEPTH, class_weight=HGB_CLASS_WEIGHT, seed=SEED):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.seed = seed

    def build(self):
        return HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=self.learning_rate,
            max_depth=self.max_depth, class_weight=self.class_weight,
            random_state=self.seed,
        )