from __future__ import annotations

from math import ceil
from time import perf_counter

import cv2
import numpy as np

from .integrations.sparkfish import decode_image_variants_with_sparkfish
from .io import load_image
from .pipeline import _build_detector, _iter_candidate_images
from .preprocess import prepare_barcode_crop
from .types import CandidateDebugResult, DebugPanel, ImageInput, PipelineDebugReport


def inspect_pipeline(
    image: ImageInput,
    *,
    detector: str = "classical",
    max_candidates: int = 4,
    mode: str = "auto",
) -> PipelineDebugReport:
    effective_mode = "robust" if mode == "auto" else mode
    total_started = perf_counter()
    array = load_image(image)
    region_detector = _build_detector(detector)
    detect_started = perf_counter()
    candidates = region_detector.detect(array)[:max_candidates]
    detect_elapsed_ms = round((perf_counter() - detect_started) * 1000.0, 3)
    overview_panels = _build_overview_panels(array, candidates)

    if not candidates:
        return PipelineDebugReport(
            original=array,
            overview_panels=overview_panels,
            candidates=[],
            selected_text=None,
            selected_variant=None,
            error="No PDF417 candidate region detected.",
            metadata={
                "detect_elapsed_ms": detect_elapsed_ms,
                "total_elapsed_ms": round((perf_counter() - total_started) * 1000.0, 3),
            },
        )

    candidate_results: list[CandidateDebugResult] = []
    selected_text: str | None = None
    selected_variant: str | None = None

    for rank, candidate in enumerate(candidates):
        prepare_started = perf_counter()
        prepared = prepare_barcode_crop(candidate.rectified)
        prepare_elapsed_ms = round((perf_counter() - prepare_started) * 1000.0, 3)
        variants_started = perf_counter()
        image_variants = list(_iter_candidate_images(prepared, array, candidate, mode=effective_mode))
        variant_build_elapsed_ms = round((perf_counter() - variants_started) * 1000.0, 3)
        decode = decode_image_variants_with_sparkfish(image_variants)
        decode.metadata.update(
            {
                "candidate_rank": rank,
                "prepare_elapsed_ms": prepare_elapsed_ms,
                "variant_build_elapsed_ms": variant_build_elapsed_ms,
            }
        )
        panels = _build_candidate_panels(candidate, prepared, image_variants, decode)
        candidate_results.append(
            CandidateDebugResult(
                rank=rank,
                candidate=candidate,
                prepared=prepared,
                decode=decode,
                panels=panels,
            )
        )

        if selected_text is None and decode.success and decode.text is not None:
            selected_text = decode.text
            selected_variant = f"candidate_{rank}:{decode.variant_name}"

    return PipelineDebugReport(
        original=array,
        overview_panels=overview_panels,
        candidates=candidate_results,
        selected_text=selected_text,
        selected_variant=selected_variant,
        error=None,
        metadata={
            "detect_elapsed_ms": detect_elapsed_ms,
            "total_elapsed_ms": round((perf_counter() - total_started) * 1000.0, 3),
            "candidate_count": len(candidates),
            "mode": mode,
            "effective_mode": effective_mode,
        },
    )


def display_debug_report(
    report: PipelineDebugReport,
    *,
    max_candidates: int | None = None,
    max_panels_per_candidate: int | None = 16,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - UI helper
        raise ImportError(
            "display_debug_report() needs matplotlib. Install it with `pip install matplotlib`."
        ) from exc

    _display_panels(report.overview_panels, "Overview", plt)
    if report.metadata:
        print(f"[overview timings] {report.metadata}")

    candidates = report.candidates
    if max_candidates is not None:
        candidates = candidates[:max_candidates]

    for candidate_result in candidates:
        panels = candidate_result.panels
        if max_panels_per_candidate is not None:
            panels = panels[:max_panels_per_candidate]

        title = (
            f"Candidate {candidate_result.rank} | "
            f"score={candidate_result.candidate.score:.3f} | "
            f"bbox={candidate_result.candidate.bbox}"
        )
        _display_panels(panels, title, plt)

        print(
            f"[candidate {candidate_result.rank}] "
            f"success={candidate_result.decode.success} "
            f"variant={candidate_result.decode.variant_name} "
            f"text={candidate_result.decode.text!r} "
            f"timings={candidate_result.decode.metadata}"
        )
        for attempt in candidate_result.decode.attempts:
            summary = attempt.texts[0] if attempt.texts else ""
            print(
                f"  - {attempt.variant_name}: success={attempt.success} "
                f"count={attempt.count} error={attempt.error!r} text={summary!r}"
            )


def _build_overview_panels(array: np.ndarray, candidates) -> list[DebugPanel]:
    panels = [DebugPanel(title="original", image=array, note=f"shape={tuple(array.shape)}")]
    if candidates:
        annotated = _draw_candidate_boxes(array, candidates)
        panels.append(
            DebugPanel(
                title="detections",
                image=annotated,
                note="Rojo: mejor candidato. Naranja: candidatos adicionales.",
            )
        )
        for debug_image in candidates[0].debug_images:
            panels.append(DebugPanel(title=debug_image.name, image=debug_image.image))
    return panels


def _build_candidate_panels(candidate, prepared, image_variants, decode):
    attempt_by_name = {attempt.variant_name: attempt for attempt in decode.attempts}
    panels = [
        DebugPanel(
            title="rectified",
            image=candidate.rectified,
            note=f"source={candidate.source} score={candidate.score:.3f}",
        ),
    ]
    for variant_name, image in image_variants:
        attempt = attempt_by_name.get(variant_name)
        note = None
        if attempt is not None:
            if attempt.success and attempt.texts:
                note = f"OK | {attempt.texts[0]}"
            elif attempt.error:
                note = f"ERR | {attempt.error}"
            else:
                note = f"NO-READ | count={attempt.count}"
        panels.append(DebugPanel(title=variant_name, image=image, note=note))
    return panels


def _draw_candidate_boxes(image: np.ndarray, candidates) -> np.ndarray:
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    for idx, candidate in enumerate(candidates):
        x, y, w, h = candidate.bbox
        color = (0, 0, 255) if idx == 0 else (0, 165, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3 if idx == 0 else 2)
        cv2.putText(
            canvas,
            f"#{idx} {candidate.score:.2f}",
            (x, max(24, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _display_panels(panels: list[DebugPanel], title: str, plt) -> None:
    if not panels:
        return

    cols = 2
    rows = ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, max(4, rows * 3.8)))
    fig.suptitle(title)
    axes = np.atleast_1d(axes).ravel()

    for ax, panel in zip(axes, panels, strict=False):
        image = panel.image
        if image.ndim == 3 and image.shape[2] == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        if panel.note:
            ax.set_title(f"{panel.title}\n{panel.note}", fontsize=10)
        else:
            ax.set_title(panel.title, fontsize=10)
        ax.axis("off")

    for ax in axes[len(panels) :]:
        ax.axis("off")

    fig.tight_layout()
    plt.show()
