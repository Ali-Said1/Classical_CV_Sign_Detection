"""Common interface for every classifier."""
from abc import ABC, abstractmethod


class Classifier(ABC):
    """Wrapper around an sklearn estimator."""

    name: str = "base"
    title: str = "Base" 

    @abstractmethod
    def build(self):
        """Return a fresh, unfitted sklearn estimator."""

    def fit(self, X, y):
        self.model = self.build()
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)