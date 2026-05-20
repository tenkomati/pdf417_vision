from __future__ import annotations

import cv2
import numpy as np

from pathlib import Path

from pdf417_vision import (
    detect,
    detect_and_prepare,
    detect_prepare_and_decode,
    inspect_pipeline,
    prepare,
    read_text,
)


def _synthetic_pdf417_like_image() -> np.ndarray:
    canvas = np.full((400, 600, 3), 255, dtype=np.uint8)
    x0, y0, w, h = 120, 130, 320, 110
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (245, 245, 245), -1)

    rng = np.random.default_rng(7)
    x = x0 + 8
    while x < x0 + w - 8:
        bar_w = int(rng.integers(2, 7))
        if rng.random() > 0.35:
            cv2.rectangle(canvas, (x, y0 + 6), (min(x + bar_w, x0 + w - 8), y0 + h - 6), (0, 0, 0), -1)
        x += bar_w

    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    return canvas


def test_detect_returns_candidates_for_synthetic_barcode() -> None:
    image = _synthetic_pdf417_like_image()
    candidates = detect(image)
    assert candidates
    assert candidates[0].rectified.size > 0


def test_prepare_returns_variants_for_candidate() -> None:
    image = _synthetic_pdf417_like_image()
    candidate = detect(image)[0]
    prepared = prepare(candidate)

    assert prepared.primary.size > 0
    assert prepared.grayscale.shape == prepared.primary.shape
    assert [variant.name for variant in prepared.variants] == [
        "gray",
        "enhanced",
        "neutral_black_only",
        "neutral_black_only_otsu",
        "artifact_cleaned",
        "artifact_cleaned_otsu",
        "binary_otsu",
        "binary_adaptive",
        "binary_otsu_inv",
        "binary_adaptive_inv",
    ]
    assert prepared.primary_to_pil().size == (prepared.primary.shape[1], prepared.primary.shape[0])
    assert prepared.variants_by_name()["binary_otsu"].to_pil().size == (
        prepared.primary.shape[1],
        prepared.primary.shape[0],
    )


def test_detect_and_prepare_returns_structured_result() -> None:
    image = _synthetic_pdf417_like_image()
    result = detect_and_prepare(image)

    assert result.error is None
    assert result.candidate is not None
    assert result.candidates
    assert result.prepared is not None
    assert result.prepared.primary.dtype == np.uint8


def test_detect_prepare_and_decode_decodes_workspace_example() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    result, decode_result = detect_prepare_and_decode(image_path)

    assert result.error is None
    assert result.candidate is not None
    assert decode_result is not None
    assert decode_result.success is True
    assert decode_result.text == "Explicit is better than implicit"


def test_read_text_returns_workspace_example_text() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    assert read_text(image_path) == "Explicit is better than implicit"


def test_inspect_pipeline_returns_debug_report() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    report = inspect_pipeline(image_path, max_candidates=2)

    assert report.error is None
    assert report.overview_panels
    assert report.candidates
    assert report.selected_text == "Explicit is better than implicit"
    assert report.candidates[0].panels


def test_fast_mode_decodes_workspace_example_with_fewer_variants() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    _, robust_decode = detect_prepare_and_decode(image_path, mode="robust")
    _, fast_decode = detect_prepare_and_decode(image_path, mode="fast")

    assert robust_decode is not None and robust_decode.success is True
    assert fast_decode is not None and fast_decode.success is True
    assert fast_decode.text == "Explicit is better than implicit"
    assert fast_decode.metadata["attempt_count"] < robust_decode.metadata["attempt_count"]


def test_auto_mode_prefers_fast_when_fast_succeeds() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    _, fast_decode = detect_prepare_and_decode(image_path, mode="fast")
    _, auto_decode = detect_prepare_and_decode(image_path, mode="auto")

    assert fast_decode is not None and auto_decode is not None
    assert auto_decode.success is True
    assert auto_decode.text == "Explicit is better than implicit"
    assert auto_decode.metadata["attempt_count"] == fast_decode.metadata["attempt_count"]
    assert auto_decode.metadata["requested_mode"] == "auto"


def test_read_text_handles_45_degree_rotation() -> None:
    image_path = Path(__file__).resolve().parent.parent / "Explicit is better than implicit.png"
    image = cv2.imread(str(image_path))
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 45, 1.0)
    abs_cos = abs(matrix[0, 0])
    abs_sin = abs(matrix[0, 1])
    bound_w = int(height * abs_sin + width * abs_cos)
    bound_h = int(height * abs_cos + width * abs_sin)
    matrix[0, 2] += bound_w / 2.0 - width / 2.0
    matrix[1, 2] += bound_h / 2.0 - height / 2.0
    rotated = cv2.warpAffine(image, matrix, (bound_w, bound_h), borderValue=(255, 255, 255))

    assert read_text(rotated) == "Explicit is better than implicit"
