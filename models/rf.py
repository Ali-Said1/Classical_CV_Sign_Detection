"""Random Forest."""
from sklearn.ensemble import RandomForestClassifier

from .base import Classifier
from .config import SEED, RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_CLASS_WEIGHT, RF_N_JOBS

class RFClassifier(Classifier):
    name = "rf"
    title = "Random Forest"

    def __init__(self, n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH,
             class_weight=RF_CLASS_WEIGHT, n_jobs=RF_N_JOBS, seed=SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.seed = seed

    def build(self):
        return RandomForestClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            class_weight=self.class_weight, n_jobs=self.n_jobs,
            random_state=self.seed,
        )