from __future__ import annotations

import cv2
import numpy as np

from .io import to_grayscale
from .types import PreparedBarcode, PreparedVariant


def enhance_grayscale(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )


def resize_longest_side(image: np.ndarray, max_side: int = 1600) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image.copy(), 1.0

    scale = max_side / float(longest)
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return resized, scale


def prepare_barcode_crop(
    image: np.ndarray,
    *,
    target_height: int = 180,
    margin: int = 8,
) -> PreparedBarcode:
    color_variants: list[PreparedVariant] = []
    if image.ndim == 3 and image.shape[2] >= 3:
        neutral_black_only, neutral_black_metadata = isolate_neutral_black(image)
        color_variants.extend(
            [
                PreparedVariant(
                    name="neutral_black_only",
                    image=neutral_black_only,
                    description="Preserva negros neutros y vuelve el resto a blanco para eliminar manchas marrones.",
                    metadata=neutral_black_metadata,
                ),
                PreparedVariant(
                    name="neutral_black_only_otsu",
                    image=255 - _binary_otsu(neutral_black_only),
                    description="Version binaria del aislamiento de negros neutros.",
                    metadata=neutral_black_metadata | {"thresholding": "neutral_black_only_otsu"},
                ),
            ]
        )

    gray = to_grayscale(image)
    oriented, rotated = _orient_wide(gray)
    trimmed, trim_bbox = _trim_to_barcode(oriented, margin=margin)
    scaled, scale = _scale_to_target_height(trimmed, target_height=target_height)
    enhanced = enhance_grayscale(scaled)
    denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
    sharpened = _unsharp_mask(denoised)
    artifact_cleaned, artifact_metadata = _whiten_dark_artifacts(sharpened)
    binary_otsu = _binary_otsu(sharpened)
    binary_adaptive = _binary_adaptive(sharpened)
    artifact_cleaned_otsu = 255 - _binary_otsu(artifact_cleaned)

    variants = [
        PreparedVariant(
            name="gray",
            image=scaled,
            description="Recorte rectificado, orientado horizontalmente y escalado.",
            metadata={"scale": scale},
        ),
        PreparedVariant(
            name="enhanced",
            image=sharpened,
            description="Escala de grises mejorada con CLAHE, denoise y unsharp mask.",
            metadata={"scale": scale},
        ),
        *color_variants,
        PreparedVariant(
            name="artifact_cleaned",
            image=artifact_cleaned,
            description="Limpieza selectiva de manchas oscuras, preservando barras verticales.",
            metadata=artifact_metadata | {"scale": scale},
        ),
        PreparedVariant(
            name="artifact_cleaned_otsu",
            image=artifact_cleaned_otsu,
            description="Version binaria de la limpieza selectiva de manchas oscuras.",
            metadata=artifact_metadata | {"scale": scale, "thresholding": "artifact_cleaned_otsu"},
        ),
        PreparedVariant(
            name="binary_otsu",
            image=255 - binary_otsu,
            description="Binarizacion Otsu con barras negras sobre fondo blanco.",
            metadata={"thresholding": "otsu"},
        ),
        PreparedVariant(
            name="binary_adaptive",
            image=255 - binary_adaptive,
            description="Binarizacion adaptativa con barras negras sobre fondo blanco.",
            metadata={"thresholding": "adaptive"},
        ),
        PreparedVariant(
            name="binary_otsu_inv",
            image=binary_otsu,
            description="Binarizacion Otsu invertida, por compatibilidad y diagnostico.",
            metadata={"thresholding": "otsu_inv"},
        ),
        PreparedVariant(
            name="binary_adaptive_inv",
            image=binary_adaptive,
            description="Binarizacion adaptativa invertida, por compatibilidad y diagnostico.",
            metadata={"thresholding": "adaptive_inv"},
        ),
    ]

    return PreparedBarcode(
        rectified=oriented,
        grayscale=scaled,
        primary=sharpened,
        variants=variants,
        metadata={
            "rotated": rotated,
            "trim_bbox": trim_bbox,
            "scale": scale,
            "target_height": target_height,
            "output_shape": tuple(int(v) for v in sharpened.shape),
        },
    )


def _orient_wide(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    if gray.shape[0] <= gray.shape[1]:
        return gray, False
    return cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE), True


def _trim_to_barcode(gray: np.ndarray, *, margin: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    inverted = 255 - gray
    _, mask = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return gray.copy(), (0, 0, gray.shape[1], gray.shape[0])

    x, y, w, h = cv2.boundingRect(coords)
    x0 = max(x - margin, 0)
    y0 = max(y - margin, 0)
    x1 = min(x + w + margin, gray.shape[1])
    y1 = min(y + h + margin, gray.shape[0])
    return gray[y0:y1, x0:x1].copy(), (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


def _scale_to_target_height(gray: np.ndarray, *, target_height: int) -> tuple[np.ndarray, float]:
    height = gray.shape[0]
    if height <= 0:
        return gray.copy(), 1.0

    scale = max(target_height / float(height), 1.0)
    if abs(scale - 1.0) < 1e-6:
        return gray.copy(), 1.0

    scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return scaled, scale


def _unsharp_mask(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.2)
    return cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)


def _binary_otsu(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def _binary_adaptive(gray: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5,
    )


def _whiten_dark_artifacts(gray: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    threshold_value, dark_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )

    height, width = gray.shape[:2]
    vertical_kernel_height = max(5, min(height // 4, 21))
    preserve_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_kernel_height))
    preserved_bars = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, preserve_kernel)
    preserved_bars = cv2.dilate(
        preserved_bars,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    artifact_candidates = cv2.bitwise_and(dark_mask, cv2.bitwise_not(preserved_bars))
    artifact_mask = np.zeros_like(artifact_candidates)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(artifact_candidates, connectivity=8)

    kept_components = 0
    for label in range(1, component_count):
        x, y, w, h, area = stats[label]
        if area < 4:
            continue

        # Keep only non bar-like dark shapes: blobs, smears, and short/wide marks.
        bar_like = h >= max(height * 0.55, 18) and w <= max(6, width * 0.035)
        if bar_like:
            continue

        artifact_mask[labels == label] = 255
        kept_components += 1

    cleaned = gray.copy()
    cleaned[artifact_mask > 0] = 255
    return cleaned, {
        "artifact_threshold": int(threshold_value),
        "artifact_components_removed": int(kept_components),
    }


def isolate_neutral_black(
    image: np.ndarray,
    *,
    max_channel_delta: int = 18,
    max_value: int = 120,
) -> tuple[np.ndarray, dict[str, int]]:
    if image.ndim != 3 or image.shape[2] < 3:
        gray = to_grayscale(image)
        return gray, {
            "neutral_black_retained_pixels": int(gray.size),
            "neutral_black_channel_delta": int(max_channel_delta),
            "neutral_black_max_value": int(max_value),
        }

    bgr = image[:, :, :3]
    maxc = np.max(bgr, axis=2)
    minc = np.min(bgr, axis=2)
    mask = (maxc - minc <= max_channel_delta) & (maxc <= max_value)

    isolated = np.full((image.shape[0], image.shape[1]), 255, dtype=np.uint8)
    isolated[mask] = to_grayscale(bgr)[mask]
    return isolated, {
        "neutral_black_retained_pixels": int(mask.sum()),
        "neutral_black_channel_delta": int(max_channel_delta),
        "neutral_black_max_value": int(max_value),
    }


def find_dark_neutral_barcode_rois(
    image: np.ndarray,
    *,
    max_rois: int = 3,
    max_channel_delta: int = 12,
    max_value: int = 80,
) -> list[tuple[np.ndarray, dict[str, int | float | tuple[int, int, int, int]]]]:
    if image.ndim != 3 or image.shape[2] < 3:
        return []

    neutral_black, metadata = isolate_neutral_black(
        image,
        max_channel_delta=max_channel_delta,
        max_value=max_value,
    )
    mask = np.where(neutral_black < 250, 255, 0).astype(np.uint8)
    if not np.any(mask):
        return []

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    rois: list[tuple[np.ndarray, dict[str, int | float | tuple[int, int, int, int]]]] = []
    image_area = image.shape[0] * image.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < max(2000, image_area * 0.002):
            continue
        aspect_ratio = w / max(h, 1)
        if aspect_ratio < 2.5:
            continue

        x0 = max(x - 8, 0)
        y0 = max(y - 8, 0)
        x1 = min(x + w + 8, image.shape[1])
        y1 = min(y + h + 8, image.shape[0])
        crop = image[y0:y1, x0:x1].copy()
        rois.append(
            (
                crop,
                metadata
                | {
                    "bbox": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                    "area_ratio": float(area / image_area),
                    "aspect_ratio": float(aspect_ratio),
                },
            )
        )
        if len(rois) >= max_rois:
            break

    return rois
