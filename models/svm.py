"""RBF SVM with feature standardisation."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .base import Classifier
from .config import SEED, SVM_KERNEL, SVM_C, SVM_GAMMA, SVM_CLASS_WEIGHT

class SVMClassifier(Classifier):
    name = "svm"
    title = "SVM (RBF)"

    def __init__(self, kernel=SVM_KERNEL, C=SVM_C, gamma=SVM_GAMMA,
             class_weight=SVM_CLASS_WEIGHT, seed=SEED):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.seed = seed

    def build(self):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel=self.kernel, C=self.C, gamma=self.gamma,
                class_weight=self.class_weight, random_state=self.seed,
            )),
        ])