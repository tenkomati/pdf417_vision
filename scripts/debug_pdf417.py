from __future__ import annotations

import argparse

from pdf417_vision import display_debug_report, inspect_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual debug for the PDF417 detection pipeline.")
    parser.add_argument("image", help="Path to the image to inspect.")
    parser.add_argument("--detector", default="classical", choices=("classical", "learned"))
    parser.add_argument("--mode", default="auto", choices=("auto", "robust", "fast"))
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--max-panels", type=int, default=16)
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Only print the textual summary and skip matplotlib rendering.",
    )
    args = parser.parse_args()

    report = inspect_pipeline(
        args.image,
        detector=args.detector,
        max_candidates=args.max_candidates,
        mode=args.mode,
    )

    print(f"error={report.error!r}")
    print(f"timings={report.metadata!r}")
    print(f"selected_variant={report.selected_variant!r}")
    print(f"selected_text={report.selected_text!r}")
    print(f"candidate_count={len(report.candidates)}")

    for candidate_result in report.candidates:
        print(
            f"[candidate {candidate_result.rank}] "
            f"bbox={candidate_result.candidate.bbox} "
            f"score={candidate_result.candidate.score:.3f} "
            f"success={candidate_result.decode.success} "
            f"variant={candidate_result.decode.variant_name!r} "
            f"timings={candidate_result.decode.metadata!r}"
        )
        for attempt in candidate_result.decode.attempts:
            preview = attempt.texts[0] if attempt.texts else ""
            print(
                f"  - {attempt.variant_name}: success={attempt.success} "
                f"count={attempt.count} elapsed_ms={attempt.metadata.get('elapsed_ms')} "
                f"error={attempt.error!r} text={preview!r}"
            )

    if args.no_display:
        return

    try:
        display_debug_report(
            report,
            max_candidates=args.max_candidates,
            max_panels_per_candidate=args.max_panels,
        )
    except ImportError as exc:
        print(exc)


if __name__ == "__main__":
    main()
