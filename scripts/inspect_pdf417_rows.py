from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pdf417_vision import detect
from pdf417_vision.decoder.codewords import (
    MODULES_IN_CODEWORD,
    MODULES_IN_STOP_PATTERN,
    START_PATTERN_RUNS,
    STOP_PATTERN_RUNS,
    decode_module_counts,
)
from pdf417_vision.decoder.core import PDF417Decoder
from pdf417_vision.io import load_image, to_grayscale
from pdf417_vision.preprocess import binarize, enhance_grayscale


def format_list(values: list[int] | list[float]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def normalize_runs_to_17(runs: list[int]) -> list[int]:
    total = sum(runs)
    if total <= 0:
        return runs
    scaled = [max(int(round(run * 17.0 / total)), 1) for run in runs]
    diff = 17 - sum(scaled)
    while diff != 0:
        if diff > 0:
            idx = int(np.argmax(scaled))
            scaled[idx] += 1
            diff -= 1
        else:
            candidates = [idx for idx, value in enumerate(scaled) if value > 1]
            if not candidates:
                break
            idx = candidates[int(np.argmax([scaled[i] for i in candidates]))]
            scaled[idx] -= 1
            diff += 1
    return scaled


def inspect_row(image_path: Path, row_limit: int = 8) -> None:
    image = load_image(image_path)
    candidates = detect(image)
    if not candidates:
        raise SystemExit("No detection candidates found.")

    candidate = candidates[0]
    decoder = PDF417Decoder()
    gray = to_grayscale(candidate.rectified)
    enhanced = enhance_grayscale(gray)
    binary = binarize(enhanced)
    if float(np.mean(binary)) < 127.0:
        binary = 255 - binary

    geometry = decoder._estimate_border_geometry(binary)
    if geometry is None:
        raise SystemExit("Could not estimate border geometry.")

    print(f"image={image_path}")
    print(f"bbox={candidate.bbox}")
    print(f"scanlines={len(geometry['scanlines'])}")
    print(f"module_width_guess={geometry['module_width']:.3f}")
    print()

    printed = 0
    for y in geometry["scanlines"]:
        if printed >= row_limit:
            break

        line = (binary[y] == 0).astype(np.uint8)
        black_positions = np.flatnonzero(line > 0)
        if black_positions.size == 0:
            continue

        first_black = int(black_positions[0])
        last_black = int(black_positions[-1])
        trimmed = line[first_black : last_black + 1]
        runs = decoder._run_lengths(trimmed)
        start_idx = decoder._locate_guided_pattern(
            runs,
            START_PATTERN_RUNS,
            first_black,
            geometry,
            y,
            side="start",
        )
        stop_idx = decoder._locate_guided_pattern(
            runs,
            STOP_PATTERN_RUNS,
            first_black,
            geometry,
            y,
            side="stop",
        )
        if start_idx is None or stop_idx is None:
            continue

        min_stop = start_idx + len(START_PATTERN_RUNS) + 16
        if stop_idx <= min_stop:
            continue

        start_offset = sum(runs[: start_idx + len(START_PATTERN_RUNS)])
        stop_offset = sum(runs[:stop_idx])
        between = runs[start_idx + len(START_PATTERN_RUNS) : stop_idx]
        if len(between) < 24:
            continue

        start_run_width = sum(runs[start_idx : start_idx + len(START_PATTERN_RUNS)])
        stop_run_width = sum(runs[stop_idx : stop_idx + len(STOP_PATTERN_RUNS)])
        module_width = (
            start_run_width / MODULES_IN_CODEWORD
            + stop_run_width / MODULES_IN_STOP_PATTERN
        ) / 2.0
        payload_width = stop_offset - start_offset
        estimated_codewords = max(int(round(payload_width / (module_width * MODULES_IN_CODEWORD))), 0)
        if estimated_codewords < 3:
            continue

        cumulative = np.cumsum([0.0, *between], dtype=np.float32)
        boundaries = np.linspace(0.0, float(sum(between)), estimated_codewords + 1)

        print(f"row_y={y} width={last_black-first_black+1} runs={len(runs)} estimated_codewords={estimated_codewords}")
        print(f"start_idx={start_idx} stop_idx={stop_idx} start_offset={start_offset} stop_offset={stop_offset}")
        print(f"between_runs_head={format_list(between[:24])}")
        print("segments:")
        for idx in range(estimated_codewords):
            start_target = boundaries[idx]
            end_target = boundaries[idx + 1]
            seg_start = int(np.searchsorted(cumulative, start_target, side="left"))
            seg_end = int(np.searchsorted(cumulative, end_target, side="left"))
            seg_end = max(seg_end, seg_start + 1)
            if idx == estimated_codewords - 1:
                seg_end = len(between)
            raw_chunk = between[seg_start:seg_end]
            normalized = normalize_runs_to_17(raw_chunk)
            decoded = decoder._normalize_run_chunk(raw_chunk)
            if decoded is None:
                print(f"  cw[{idx}] raw={format_list(raw_chunk)} normalized17={format_list(normalized)} decoded=None")
                continue
            symbol, codeword, bucket = decode_module_counts(decoded)
            print(
                "  "
                + f"cw[{idx}] raw={format_list(raw_chunk)} "
                + f"norm17={format_list(normalized)} "
                + f"decoder_norm={format_list(decoded)} "
                + f"codeword={codeword} bucket={bucket} symbol=0x{symbol:x}"
            )
        print()
        printed += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()
    inspect_row(args.image, row_limit=args.rows)


if __name__ == "__main__":
    main()
