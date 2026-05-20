from __future__ import annotations

import cv2
import numpy as np

from ..geometry import bbox_from_polygon, rectified_crop
from ..io import to_grayscale
from ..preprocess import enhance_grayscale, resize_longest_side
from ..types import DebugImage, DetectionCandidate
from .base import BaseDetector


class ClassicalPDF417Detector(BaseDetector):
    def __init__(
        self,
        *,
        max_side: int = 1600,
        min_area_ratio: float = 0.002,
        min_aspect_ratio: float = 1.4,
        max_candidates: int = 10,
    ) -> None:
        self.max_side = max_side
        self.min_area_ratio = min_area_ratio
        self.min_aspect_ratio = min_aspect_ratio
        self.max_candidates = max_candidates

    def detect(self, image: np.ndarray) -> list[DetectionCandidate]:
        resized, scale = resize_longest_side(image, max_side=self.max_side)
        gray = to_grayscale(resized)
        enhanced = enhance_grayscale(gray)

        grad_x = cv2.Scharr(enhanced, cv2.CV_32F, 1, 0)
        grad_x = cv2.convertScaleAbs(grad_x)
        blackhat = cv2.morphologyEx(
            enhanced,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (21, 7)),
        )

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 9))
        opened_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        masks = [
            self._build_mask(grad_x, close_kernel, opened_kernel),
            self._build_mask(blackhat, close_kernel, opened_kernel),
        ]

        image_area = resized.shape[0] * resized.shape[1]

        candidates: list[DetectionCandidate] = []
        seen_boxes: set[tuple[int, int, int, int]] = set()
        for mask_name, mask in zip(("gradient", "blackhat"), masks, strict=True):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in sorted(contours, key=cv2.contourArea, reverse=True):
                area = cv2.contourArea(contour)
                if area < image_area * self.min_area_ratio:
                    continue

                rect = cv2.minAreaRect(contour)
                (cx, cy), (w, h), angle = rect
                if min(w, h) < 20:
                    continue

                aspect_ratio = max(w, h) / max(min(w, h), 1.0)
                if aspect_ratio < self.min_aspect_ratio:
                    continue

                polygon = cv2.boxPoints(rect).astype(np.float32)
                if scale != 1.0:
                    polygon /= scale

                bbox = bbox_from_polygon(polygon)
                dedupe_key = tuple(int(round(v / 8.0)) for v in bbox)
                if dedupe_key in seen_boxes:
                    continue
                seen_boxes.add(dedupe_key)

                crop = rectified_crop(image, polygon)
                score = self._score_candidate(crop, area / image_area, aspect_ratio)
                candidates.append(
                    DetectionCandidate(
                        score=score,
                        bbox=bbox,
                        polygon=polygon,
                        rectified=crop,
                        source="classical",
                        metadata={
                            "area_ratio": float(area / image_area),
                            "aspect_ratio": float(aspect_ratio),
                            "center": (float(cx), float(cy)),
                            "angle": float(angle),
                            "mask_source": mask_name,
                        },
                        debug_images=[
                            DebugImage(name="gradient_x", image=grad_x),
                            DebugImage(name="blackhat", image=blackhat),
                            DebugImage(name=f"{mask_name}_mask", image=mask),
                        ],
                    )
                )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[: self.max_candidates]

    def _build_mask(
        self,
        signal: np.ndarray,
        close_kernel: np.ndarray,
        opened_kernel: np.ndarray,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(signal, (9, 9), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, opened_kernel, iterations=1)
        mask = cv2.dilate(mask, None, iterations=2)
        return mask

    def _score_candidate(self, crop: np.ndarray, area_ratio: float, aspect_ratio: float) -> float:
        gray = to_grayscale(crop)
        vertical_profile = np.abs(np.diff(gray.astype(np.float32), axis=1)).mean()
        normalized_edges = min(vertical_profile / 64.0, 1.0)
        shape_bonus = min(aspect_ratio / 8.0, 1.0)
        area_bonus = min(area_ratio / 0.05, 1.0)
        return float(0.5 * normalized_edges + 0.3 * shape_bonus + 0.2 * area_bonus)
