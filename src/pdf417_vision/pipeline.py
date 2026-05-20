from __future__ import annotations

import cv2
from time import perf_counter

from .detectors.classical import ClassicalPDF417Detector
from .detectors.learned import LearnedPDF417Detector
from .integrations.sparkfish import decode_image_variants_with_sparkfish
from .io import load_image, to_grayscale
from .preprocess import find_dark_neutral_barcode_rois, prepare_barcode_crop
from .types import (
    DetectionCandidate,
    ImageInput,
    PreparationResult,
    PreparedBarcode,
    SparkfishDecodeResult,
)

FAST_PREPARED_VARIANTS = {
    "prepared_primary",
    "prepared_grayscale",
    "prepared_variant:enhanced",
    "prepared_variant:neutral_black_only",
    "prepared_variant:artifact_cleaned",
}

FAST_BBOX_VARIANTS = {
    "bbox_raw_gray_px40_py0",
    "bbox_prepared_primary_px40_py0",
    "bbox_prepared_grayscale_px40_py0",
    "bbox_prepared_variant:enhanced_px40_py0",
    "bbox_prepared_variant:neutral_black_only_px40_py0",
    "bbox_raw_gray_px20_py0",
    "bbox_prepared_primary_px20_py0",
}

FAST_ROI_VARIANTS = {
    "roi_raw_gray_0",
    "roi_prepared_primary_0",
    "roi_prepared_grayscale_0",
    "roi_prepared_variant:enhanced_0",
    "roi_prepared_variant:neutral_black_only_0",
}


def detect(image: ImageInput, *, detector: str = "classical") -> list[DetectionCandidate]:
    array = load_image(image)
    return _build_detector(detector).detect(array)


def prepare(candidate: DetectionCandidate) -> PreparedBarcode:
    return prepare_barcode_crop(candidate.rectified)


def detect_and_prepare(image: ImageInput, *, detector: str = "classical") -> PreparationResult:
    array = load_image(image)
    region_detector = _build_detector(detector)
    detect_started = perf_counter()
    candidates = region_detector.detect(array)
    detect_elapsed_ms = round((perf_counter() - detect_started) * 1000.0, 3)
    if not candidates:
        return PreparationResult(
            candidate=None,
            candidates=[],
            prepared=None,
            error="No PDF417 candidate region detected.",
            metadata={"detect_elapsed_ms": detect_elapsed_ms},
        )

    best = candidates[0]
    prepare_started = perf_counter()
    prepared = prepare(best)
    prepare_elapsed_ms = round((perf_counter() - prepare_started) * 1000.0, 3)
    return PreparationResult(
        candidate=best,
        candidates=candidates,
        prepared=prepared,
        error=None,
        metadata={
            "detect_elapsed_ms": detect_elapsed_ms,
            "prepare_elapsed_ms": prepare_elapsed_ms,
            "candidate_count": len(candidates),
        },
    )


def detect_prepare_and_decode(
    image: ImageInput,
    *,
    detector: str = "classical",
    max_candidates: int = 4,
    rotation_fallbacks: tuple[int, ...] = (90, -90, 45, -45),
    mode: str = "auto",
) -> tuple[PreparationResult, SparkfishDecodeResult | None]:
    array = load_image(image)
    total_started = perf_counter()
    modes_to_try = _mode_sequence(mode)
    best_result: PreparationResult | None = None
    best_decode: SparkfishDecodeResult | None = None

    for rotation_label, rotated in [("rot0", array)] + [
        (f"rot{angle}", _rotate_image(array, angle)) for angle in rotation_fallbacks
    ]:
        for effective_mode in modes_to_try:
            prepared_result, decode_result = _detect_prepare_and_decode_array(
                rotated,
                detector=detector,
                max_candidates=max_candidates,
                rotation_label=rotation_label,
                mode=effective_mode,
            )
            if best_result is None or (best_result.prepared is None and prepared_result.prepared is not None):
                best_result = prepared_result
                best_decode = decode_result
            if decode_result is not None and decode_result.success:
                _attach_total_elapsed(prepared_result, decode_result, total_started, requested_mode=mode)
                return prepared_result, decode_result

    assert best_result is not None
    _attach_total_elapsed(best_result, best_decode, total_started, requested_mode=mode)
    return best_result, best_decode


def read_text(
    image: ImageInput,
    *,
    detector: str = "classical",
    max_candidates: int = 4,
    rotation_fallbacks: tuple[int, ...] = (90, -90, 45, -45),
    mode: str = "auto",
) -> str:
    prepared_result, decode_result = detect_prepare_and_decode(
        image,
        detector=detector,
        max_candidates=max_candidates,
        rotation_fallbacks=rotation_fallbacks,
        mode=mode,
    )
    if prepared_result.error is not None:
        raise ValueError(prepared_result.error)
    if decode_result is None or not decode_result.success or decode_result.text is None:
        detail = decode_result.error if decode_result is not None else "No decode result available."
        raise ValueError(f"Could not decode PDF417 text. {detail}")
    return decode_result.text


def _iter_candidate_images(
    prepared: PreparedBarcode,
    image,
    candidate: DetectionCandidate,
    *,
    mode: str,
):
    prepared_variants = [
        ("prepared_primary", prepared.primary),
        ("prepared_rectified", prepared.rectified),
        ("prepared_grayscale", prepared.grayscale),
    ]
    prepared_variants.extend((f"prepared_variant:{variant.name}", variant.image) for variant in prepared.variants)
    for item in _filter_variants(prepared_variants, FAST_PREPARED_VARIANTS, mode=mode):
        yield item

    for pad_x, pad_y in ((0, 0), (20, 0), (40, 0), (20, 10), (40, 10)):
        raw_crop = _crop_bbox(image, candidate.bbox, pad_x=pad_x, pad_y=pad_y)
        if raw_crop is None:
            continue

        gray = to_grayscale(raw_crop)
        bbox_variants = [
            (f"bbox_raw_gray_px{pad_x}_py{pad_y}", gray),
            (
                f"bbox_raw_otsu_px{pad_x}_py{pad_y}",
                cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
            ),
        ]

        bbox_prepared = prepare_barcode_crop(raw_crop, target_height=180, margin=8)
        bbox_variants.extend(
            [
                (f"bbox_prepared_primary_px{pad_x}_py{pad_y}", bbox_prepared.primary),
                (f"bbox_prepared_rectified_px{pad_x}_py{pad_y}", bbox_prepared.rectified),
                (f"bbox_prepared_grayscale_px{pad_x}_py{pad_y}", bbox_prepared.grayscale),
            ]
        )
        bbox_variants.extend(
            (f"bbox_prepared_variant:{variant.name}_px{pad_x}_py{pad_y}", variant.image)
            for variant in bbox_prepared.variants
        )
        for item in _filter_variants(bbox_variants, FAST_BBOX_VARIANTS, mode=mode):
            yield item

    for roi_index, (roi_crop, roi_metadata) in enumerate(find_dark_neutral_barcode_rois(candidate.rectified)):
        roi_gray = to_grayscale(roi_crop)
        roi_variants = [
            (f"roi_raw_gray_{roi_index}", roi_gray),
            (
                f"roi_raw_otsu_{roi_index}",
                cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1],
            ),
        ]
        roi_prepared = prepare_barcode_crop(roi_crop, target_height=84, margin=4)
        roi_variants.extend(
            [
                (f"roi_prepared_primary_{roi_index}", roi_prepared.primary),
                (f"roi_prepared_rectified_{roi_index}", roi_prepared.rectified),
                (f"roi_prepared_grayscale_{roi_index}", roi_prepared.grayscale),
            ]
        )
        roi_variants.extend(
            (f"roi_prepared_variant:{variant.name}_{roi_index}", variant.image)
            for variant in roi_prepared.variants
        )
        for item in _filter_variants(roi_variants, FAST_ROI_VARIANTS, mode=mode):
            yield item


def _detect_prepare_and_decode_array(
    array,
    *,
    detector: str,
    max_candidates: int,
    rotation_label: str,
    mode: str,
) -> tuple[PreparationResult, SparkfishDecodeResult | None]:
    stage_started = perf_counter()
    prepared_result = detect_and_prepare(array, detector=detector)
    if prepared_result.prepared is None:
        prepared_result.metadata["rotation_label"] = rotation_label
        prepared_result.metadata["stage_elapsed_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        return prepared_result, None

    candidates = prepared_result.candidates[:max_candidates]
    variant_build_started = perf_counter()
    image_variants = []
    for idx, candidate in enumerate(candidates):
        candidate_prepare_started = perf_counter()
        prepared = prepare(candidate)
        candidate.metadata["prepare_elapsed_ms"] = round(
            (perf_counter() - candidate_prepare_started) * 1000.0,
            3,
        )
        image_variants.extend(
            (f"{rotation_label}:candidate_{idx}:{name}", variant)
            for name, variant in _iter_candidate_images(prepared, array, candidate, mode=mode)
        )
    variant_build_elapsed_ms = round((perf_counter() - variant_build_started) * 1000.0, 3)

    decode_started = perf_counter()
    decode_result = decode_image_variants_with_sparkfish(image_variants)
    decode_elapsed_ms = round((perf_counter() - decode_started) * 1000.0, 3)
    prepared_result.metadata.update(
        {
            "rotation_label": rotation_label,
            "variant_build_elapsed_ms": variant_build_elapsed_ms,
            "stage_elapsed_ms": round((perf_counter() - stage_started) * 1000.0, 3),
            "variant_count": len(image_variants),
            "mode": mode,
        }
    )
    if decode_result is not None:
        decode_result.metadata.update(
            {
                "rotation_label": rotation_label,
                "decode_elapsed_ms": decode_elapsed_ms,
                "mode": mode,
            }
        )
    return prepared_result, decode_result


def _rotate_image(image, angle: int):
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == -90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    abs_cos = abs(matrix[0, 0])
    abs_sin = abs(matrix[0, 1])
    bound_w = int(height * abs_sin + width * abs_cos)
    bound_h = int(height * abs_cos + width * abs_sin)
    matrix[0, 2] += bound_w / 2.0 - center[0]
    matrix[1, 2] += bound_h / 2.0 - center[1]
    border_value = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(image, matrix, (bound_w, bound_h), borderValue=border_value)


def _attach_total_elapsed(
    prepared_result: PreparationResult,
    decode_result: SparkfishDecodeResult | None,
    total_started: float,
    *,
    requested_mode: str,
) -> None:
    total_elapsed_ms = round((perf_counter() - total_started) * 1000.0, 3)
    prepared_result.metadata["total_elapsed_ms"] = total_elapsed_ms
    prepared_result.metadata["requested_mode"] = requested_mode
    if decode_result is not None:
        decode_result.metadata["pipeline_total_elapsed_ms"] = total_elapsed_ms
        decode_result.metadata["requested_mode"] = requested_mode


def _filter_variants(variants, fast_names: set[str], *, mode: str):
    if mode == "robust":
        yield from variants
        return
    if mode != "fast":
        raise ValueError(f"Unsupported mode: {mode}")
    for name, image in variants:
        if name in fast_names:
            yield name, image


def _mode_sequence(mode: str) -> tuple[str, ...]:
    if mode == "auto":
        return ("fast", "robust")
    if mode in {"fast", "robust"}:
        return (mode,)
    raise ValueError(f"Unsupported mode: {mode}")


def _crop_bbox(image, bbox: tuple[int, int, int, int], *, pad_x: int, pad_y: int):
    x, y, w, h = bbox
    height, width = image.shape[:2]
    x0 = max(x - pad_x, 0)
    y0 = max(y - pad_y, 0)
    x1 = min(x + w + pad_x, width)
    y1 = min(y + h + pad_y, height)
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1].copy()


def _build_detector(detector: str):
    if detector == "classical":
        return ClassicalPDF417Detector()
    if detector == "learned":
        return LearnedPDF417Detector()
    raise ValueError(f"Unsupported detector: {detector}")
