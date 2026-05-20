from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import DetectionCandidate


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> list[DetectionCandidate]:
        raise NotImplementedError
