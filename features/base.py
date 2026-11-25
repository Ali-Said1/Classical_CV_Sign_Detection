"""Common interface for every feature extractor."""
from abc import ABC, abstractmethod

import numpy as np


class FeatureExtractor(ABC):
    """Maps cleaned images to fixed-length float32 vectors."""

    name: str = "base"

    def fit(self, images, y=None):
        """Only needed by extractors that learn something (e.g. SIFT vocabulary)."""
        return self

    @abstractmethod
    def transform(self, images) -> np.ndarray:
        """list / array of images -> (n_samples, n_features) float32."""

    def fit_transform(self, images, y=None) -> np.ndarray:
        return self.fit(images, y).transform(images)