from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ImageInput = str | Path | np.ndarray | Image.Image


@dataclass(slots=True)
class DebugImage:
    name: str
    image: np.ndarray


@dataclass(slots=True)
class DetectionCandidate:
    score: float
    bbox: tuple[int, int, int, int]
    polygon: np.ndarray
    rectified: np.ndarray
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    debug_images: list[DebugImage] = field(default_factory=list)


@dataclass(slots=True)
class PreparedVariant:
    name: str
    image: np.ndarray
    description: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_pil(self) -> Image.Image:
        return Image.fromarray(self.image)


@dataclass(slots=True)
class PreparedBarcode:
    rectified: np.ndarray
    grayscale: np.ndarray
    primary: np.ndarray
    variants: list[PreparedVariant] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def primary_to_pil(self) -> Image.Image:
        return Image.fromarray(self.primary)

    def variants_by_name(self) -> dict[str, PreparedVariant]:
        return {variant.name: variant for variant in self.variants}


@dataclass(slots=True)
class DecodeAttempt:
    """
    Legacy compatibility type kept for the experimental in-repo decoder.
    """

    success: bool
    text: str | None = None
    error: str | None = None
    codewords: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VariantDecodeResult:
    variant_name: str
    success: bool
    texts: list[str] = field(default_factory=list)
    count: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SparkfishDecodeResult:
    success: bool
    variant_name: str | None = None
    text: str | None = None
    texts: list[str] = field(default_factory=list)
    attempts: list[VariantDecodeResult] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PreparationResult:
    candidate: DetectionCandidate | None
    candidates: list[DetectionCandidate] = field(default_factory=list)
    prepared: PreparedBarcode | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DebugPanel:
    title: str
    image: np.ndarray
    note: str | None = None


@dataclass(slots=True)
class CandidateDebugResult:
    rank: int
    candidate: DetectionCandidate
    prepared: PreparedBarcode
    decode: SparkfishDecodeResult
    panels: list[DebugPanel] = field(default_factory=list)


@dataclass(slots=True)
class PipelineDebugReport:
    original: np.ndarray
    overview_panels: list[DebugPanel] = field(default_factory=list)
    candidates: list[CandidateDebugResult] = field(default_factory=list)
    selected_text: str | None = None
    selected_variant: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
