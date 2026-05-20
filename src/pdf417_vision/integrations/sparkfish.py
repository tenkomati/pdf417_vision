from __future__ import annotations

from time import perf_counter

import numpy as np
from PIL import Image

from ..types import PreparedBarcode, SparkfishDecodeResult, VariantDecodeResult


def decode_with_sparkfish(prepared: PreparedBarcode) -> SparkfishDecodeResult:
    return decode_image_variants_with_sparkfish(list(_iter_prepared_images(prepared)))


def decode_image_variants_with_sparkfish(
    image_variants: list[tuple[str, np.ndarray]],
) -> SparkfishDecodeResult:
    from pdf417decoder import PDF417Decoder

    attempts: list[VariantDecodeResult] = []
    decode_started = perf_counter()
    for variant_name, image in image_variants:
        variant_started = perf_counter()
        try:
            decoder = PDF417Decoder(Image.fromarray(image))
            count = decoder.decode()
            texts = [decoder.barcode_data_index_to_string(i) for i in range(count)]
            success = count > 0 and len(texts) > 0
            attempt = VariantDecodeResult(
                variant_name=variant_name,
                success=success,
                texts=texts,
                count=count,
                metadata={
                    "image_shape": tuple(int(v) for v in image.shape[:2]),
                    "elapsed_ms": round((perf_counter() - variant_started) * 1000.0, 3),
                },
            )
        except Exception as exc:  # pragma: no cover - defensive wrapper around third-party code
            attempt = VariantDecodeResult(
                variant_name=variant_name,
                success=False,
                texts=[],
                count=0,
                error=str(exc),
                metadata={
                    "image_shape": tuple(int(v) for v in image.shape[:2]),
                    "elapsed_ms": round((perf_counter() - variant_started) * 1000.0, 3),
                },
            )

        attempts.append(attempt)
        if attempt.success:
            return SparkfishDecodeResult(
                success=True,
                variant_name=attempt.variant_name,
                text=attempt.texts[0],
                texts=attempt.texts,
                attempts=attempts,
                error=None,
                metadata={
                    "total_elapsed_ms": round((perf_counter() - decode_started) * 1000.0, 3),
                    "attempt_count": len(attempts),
                },
            )

    error = "Sparkfish decoder could not decode any prepared variant."
    if attempts and all(attempt.error for attempt in attempts):
        error = attempts[-1].error or error
    return SparkfishDecodeResult(
        success=False,
        variant_name=None,
        text=None,
        texts=[],
        attempts=attempts,
        error=error,
        metadata={
            "total_elapsed_ms": round((perf_counter() - decode_started) * 1000.0, 3),
            "attempt_count": len(attempts),
        },
    )


def _iter_prepared_images(prepared: PreparedBarcode):
    yield "primary", prepared.primary
    yield "rectified", prepared.rectified
    yield "grayscale", prepared.grayscale
    seen = {"primary", "rectified", "grayscale"}
    for variant in prepared.variants:
        if variant.name in seen:
            continue
        seen.add(variant.name)
        yield variant.name, variant.image
