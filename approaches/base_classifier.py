from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    probabilities: dict = field(default_factory=dict)
    explanation: str = ""
    overlay: np.ndarray = field(default=None, repr=False)


class BaseClassifier(ABC):
    """Abstract base class for all classifiers."""

    @abstractmethod
    def classify(self, img: np.ndarray) -> ClassificationResult:
        ...

    def classify_batch(self, images: list) -> list:
        return [self.classify(img) for img in images]

    @abstractmethod
    def get_name(self) -> str:
        ...
