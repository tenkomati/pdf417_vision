from __future__ import annotations

import numpy as np

from ..types import DetectionCandidate
from .base import BaseDetector


class LearnedPDF417Detector(BaseDetector):
    """
    Adapter for a future trained detector.

    Expected responsibilities:
    - localize PDF417 regions in hard images
    - return polygons in original image coordinates
    - provide confidence values compatible with the classical detector scores
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path

    def detect(self, image: np.ndarray) -> list[DetectionCandidate]:
        raise NotImplementedError(
            "LearnedPDF417Detector is a placeholder. Plug a trained model here."
        )
