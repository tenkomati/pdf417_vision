from __future__ import annotations

from itertools import islice, product

import cv2
import numpy as np

from ..io import to_grayscale
from ..preprocess import binarize, enhance_grayscale
from ..types import DecodeAttempt
from .codewords import (
    MODULES_IN_CODEWORD,
    MODULES_IN_STOP_PATTERN,
    START_PATTERN_RUNS,
    STOP_PATTERN_RUNS,
    decode_module_counts,
    match_run_pattern,
)
from .compaction import decode_codewords
from .error_correction import ChecksumError, ErrorCorrection


class PDF417Decoder:
    """
    First-pass decoder for rectified PDF417 candidate images.

    This version targets clean, perspective-corrected crops:
    - locate row bands
    - find start/stop patterns on each row
    - convert run lengths into codewords
    - infer metadata from row indicators
    - decode text/byte/numeric compaction without Reed-Solomon yet
    """

    def decode(self, rectified: np.ndarray) -> DecodeAttempt:
        gray = to_grayscale(rectified)
        if gray.shape[0] > gray.shape[1]:
            gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)

        enhanced = enhance_grayscale(gray)
        binary = binarize(enhanced)
        if np.mean(binary) < 127:
            binary = 255 - binary

        transitions = self._column_transition_score(binary)
        if transitions < 2.0:
            return DecodeAttempt(
                success=False,
                error="Candidate does not contain enough bar transitions for PDF417.",
                metadata={"transition_score": transitions},
            )

        try:
            row_payloads = self._decode_rows(binary)
            try:
                metadata = self._infer_metadata(row_payloads)
                ordered_codewords = self._collect_codewords(row_payloads, metadata)
                corrected_codewords, corrected_errors = self._apply_error_correction(
                    ordered_codewords,
                    metadata,
                )
            except Exception:
                try:
                    text, corrected_codewords, metadata, corrected_errors = self._decode_via_fallback_search(row_payloads)
                except Exception as exc:
                    return DecodeAttempt(
                        success=False,
                        error=str(exc),
                        metadata={
                            "transition_score": transitions,
                            "rows_detected": len(row_payloads),
                        },
                    )
            else:
                try:
                    text = decode_codewords(corrected_codewords)
                except Exception as exc:
                    return DecodeAttempt(
                        success=False,
                        error=f"Low-level decode succeeded but compaction failed: {exc}",
                        codewords=corrected_codewords,
                        metadata={
                            "transition_score": transitions,
                            "rows_detected": len(row_payloads),
                            "corrected_errors": corrected_errors,
                            **metadata,
                        },
                    )
            return DecodeAttempt(
                success=True,
                text=text,
                codewords=corrected_codewords,
                metadata={
                    "transition_score": transitions,
                    "rows_detected": len(row_payloads),
                    "corrected_errors": corrected_errors,
                    **metadata,
                },
            )
        except Exception as exc:
            return DecodeAttempt(
                success=False,
                error=str(exc),
                metadata={
                    "transition_score": transitions,
                    "shape": tuple(int(v) for v in binary.shape),
                },
            )

    def _decode_rows(self, binary: np.ndarray) -> list[dict]:
        payloads: list[dict] = []
        seen: set[tuple[int, int, int, int]] = set()
        geometry = self._estimate_border_geometry(binary)
        if geometry is not None:
            for row_index, y in enumerate(geometry["scanlines"]):
                line = (binary[y] == 0).astype(np.uint8)
                for row_payload in self._decode_row_hypotheses(line, row_index, geometry, y):
                    row_payload["scan_y"] = y
                    row_payload["band_index"] = row_index
                    dedupe = (
                        row_payload["row_number"],
                        row_payload["left"]["value"],
                        row_payload["right"]["value"],
                        len(row_payload["data"]),
                    )
                    if dedupe in seen:
                        continue
                    seen.add(dedupe)
                    payloads.append(row_payload)

        if not payloads:
            rows = self._find_row_bands(binary)
            if not rows:
                raise ValueError("No PDF417-like row bands found in rectified candidate.")

            row_index = 0
            for band_index, (y0, y1) in enumerate(rows):
                for y in self._sample_scanlines(y0, y1, binary.shape[0]):
                    line = (binary[y] == 0).astype(np.uint8)
                    for row_payload in self._decode_row_hypotheses(line, row_index, None, y):
                        row_payload["scan_y"] = y
                        row_payload["band_index"] = band_index
                        dedupe = (
                            row_payload["row_number"],
                            row_payload["left"]["value"],
                            row_payload["right"]["value"],
                            len(row_payload["data"]),
                        )
                        if dedupe in seen:
                            continue
                        seen.add(dedupe)
                        payloads.append(row_payload)
                    row_index += 1

        if not payloads:
            raise ValueError("Could not decode any row from the rectified barcode candidate.")
        selected = self._select_consistent_rows(payloads)
        clustered = self._cluster_vertical_rows(selected if selected else payloads)
        return clustered if clustered else (selected if selected else payloads)

    def _select_consistent_rows(self, payloads: list[dict]) -> list[dict]:
        grouped: dict[int, list[dict]] = {}
        for payload in payloads:
            grouped.setdefault(payload["scan_y"], []).append(payload)

        ordered_groups: list[tuple[int, list[dict]]] = []
        for scan_y in sorted(grouped):
            candidates = sorted(grouped[scan_y], key=self._row_payload_score, reverse=True)[:4]
            ordered_groups.append((scan_y, candidates))

        if len(ordered_groups) < 2:
            return payloads

        states: list[list[tuple[float, int | None]]] = []
        first_candidates = ordered_groups[0][1]
        first_state: list[tuple[float, int | None]] = []
        for candidate in first_candidates:
            score = self._row_payload_score(candidate) + len(candidate["data"]) * 2.0
            first_state.append((score, None))
        states.append(first_state)

        for group_index in range(1, len(ordered_groups)):
            _, candidates = ordered_groups[group_index]
            _, prev_candidates = ordered_groups[group_index - 1]
            current_state: list[tuple[float, int | None]] = []
            for candidate in candidates:
                best_score = float("-inf")
                best_prev: int | None = None
                for prev_index, prev_candidate in enumerate(prev_candidates):
                    prev_score, _ = states[group_index - 1][prev_index]
                    transition = self._row_transition_score(prev_candidate, candidate)
                    score = prev_score + self._row_payload_score(candidate) + transition
                    if score > best_score:
                        best_score = score
                        best_prev = prev_index
                current_state.append((best_score, best_prev))
            states.append(current_state)

        last_group_candidates = ordered_groups[-1][1]
        end_index = max(
            range(len(last_group_candidates)),
            key=lambda idx: states[-1][idx][0],
        )

        selected: list[dict] = []
        current_index: int | None = end_index
        for group_index in range(len(ordered_groups) - 1, -1, -1):
            if current_index is None:
                break
            selected.append(ordered_groups[group_index][1][current_index])
            _, prev_index = states[group_index][current_index]
            current_index = prev_index

        selected.reverse()
        return self._collapse_duplicate_row_numbers(selected)

    def _row_transition_score(self, prev_payload: dict, curr_payload: dict) -> float:
        prev_row = prev_payload["row_number"]
        curr_row = curr_payload["row_number"]
        delta = curr_row - prev_row
        score = 0.0
        if delta < 0:
            score -= 20.0 + abs(delta) * 3.0
        elif delta == 0:
            score += 4.0
        elif delta == 1:
            score += 6.0
        else:
            score -= (delta - 1) * 2.5

        if abs(len(curr_payload["data"]) - len(prev_payload["data"])) <= 1:
            score += 2.0
        else:
            score -= abs(len(curr_payload["data"]) - len(prev_payload["data"])) * 1.5

        if abs(curr_payload["left_row_number"] - curr_payload["right_row_number"]) <= 3:
            score += 3.0
        return score

    def _collapse_duplicate_row_numbers(self, payloads: list[dict]) -> list[dict]:
        if not payloads:
            return payloads

        grouped: dict[int, list[dict]] = {}
        for payload in payloads:
            grouped.setdefault(payload["row_number"], []).append(payload)

        collapsed: list[dict] = []
        for row_number in sorted(grouped):
            best = max(grouped[row_number], key=self._row_payload_score)
            collapsed.append(best)
        collapsed.sort(key=lambda payload: payload["scan_y"])
        return collapsed

    def _cluster_vertical_rows(self, payloads: list[dict]) -> list[dict]:
        if not payloads:
            return payloads

        ordered = sorted(payloads, key=lambda payload: payload["scan_y"])
        if len(ordered) == 1:
            only = dict(ordered[0])
            only["normalized_row_number"] = 0
            return [only]

        gaps = [
            curr["scan_y"] - prev["scan_y"]
            for prev, curr in zip(ordered, ordered[1:], strict=False)
            if curr["scan_y"] > prev["scan_y"]
        ]
        median_gap = float(np.median(gaps)) if gaps else 1.0
        cluster_gap = max(2.0, median_gap * 1.75)

        clusters: list[list[dict]] = [[ordered[0]]]
        for payload in ordered[1:]:
            if payload["scan_y"] - clusters[-1][-1]["scan_y"] <= cluster_gap:
                clusters[-1].append(payload)
            else:
                clusters.append([payload])

        estimated_total_codewords = len(clusters) * max((len(payload["data"]) for payload in ordered), default=1)
        normalized: list[dict] = []
        for cluster_index, cluster in enumerate(clusters):
            ranked_cluster = sorted(
                cluster,
                key=lambda payload: self._cluster_candidate_score(
                    payload,
                    cluster_index,
                    estimated_total_codewords,
                ),
                reverse=True,
            )
            for rank, payload in enumerate(ranked_cluster[:4]):
                clone = dict(payload)
                clone["normalized_row_number"] = cluster_index
                clone["cluster_size"] = len(cluster)
                clone["cluster_rank"] = rank
                clone["cluster_scan_y_range"] = (cluster[0]["scan_y"], cluster[-1]["scan_y"])
                normalized.append(clone)
        normalized.sort(
            key=lambda payload: (
                payload["normalized_row_number"],
                payload.get("cluster_rank", 0),
            )
        )
        return normalized

    def _cluster_candidate_score(
        self,
        payload: dict,
        cluster_index: int,
        estimated_total_codewords: int,
    ) -> tuple[float, int, float, float]:
        base_score = self._row_payload_score(payload)
        agreement = -abs(payload["left_row_number"] - payload["right_row_number"])
        first_data = payload["data"][0] if payload["data"] else -1
        descriptor_bonus = 0.0
        if cluster_index == 0:
            if 1 <= first_data <= max(estimated_total_codewords, 1):
                descriptor_bonus += 80.0 - first_data
            elif 1 <= first_data <= max(estimated_total_codewords * 2, 2):
                descriptor_bonus += 20.0
            else:
                descriptor_bonus -= 40.0
        elif cluster_index == 1 and 1 <= first_data <= max(estimated_total_codewords, 1):
            descriptor_bonus += 5.0
        return (
            descriptor_bonus + base_score,
            len(payload["data"]),
            agreement,
            -float(first_data if first_data >= 0 else 9999),
        )

    def _estimate_border_geometry(self, binary: np.ndarray) -> dict | None:
        height, width = binary.shape
        sample_margin = max(height // 20, 2)
        observations: list[dict] = []
        for y in range(sample_margin, max(height - sample_margin, sample_margin + 1)):
            line = (binary[y] == 0).astype(np.uint8)
            observation = self._find_border_observation(line, y)
            if observation is not None:
                observations.append(observation)

        if len(observations) < max(6, height // 16):
            return None

        ys = np.array([obs["y"] for obs in observations], dtype=np.float32)
        start_xs = np.array([obs["start_x"] for obs in observations], dtype=np.float32)
        stop_xs = np.array([obs["stop_x"] for obs in observations], dtype=np.float32)
        start_coeffs = np.polyfit(ys, start_xs, 1)
        stop_coeffs = np.polyfit(ys, stop_xs, 1)
        module_width = float(np.median([obs["module_width"] for obs in observations]))
        start_pattern_width = float(np.median([obs["start_pattern_width"] for obs in observations]))
        stop_pattern_width = float(np.median([obs["stop_pattern_width"] for obs in observations]))

        sorted_obs = sorted(observations, key=lambda obs: obs["y"])
        y_values = [obs["y"] for obs in sorted_obs]
        y_min = max(min(y_values), 0)
        y_max = min(max(y_values), height - 1)
        step = 1 if (y_max - y_min) <= 80 else 2
        scanlines = list(range(y_min, y_max + 1, step))
        if len(scanlines) < 3:
            return None

        return {
            "start_coeffs": start_coeffs,
            "stop_coeffs": stop_coeffs,
            "module_width": module_width,
            "start_pattern_width": start_pattern_width,
            "stop_pattern_width": stop_pattern_width,
            "scanlines": scanlines,
            "sample_count": len(observations),
        }

    def _find_border_observation(self, line: np.ndarray, y: int) -> dict | None:
        if line.max() == 0:
            return None

        black_positions = np.flatnonzero(line > 0)
        if black_positions.size == 0:
            return None

        first_black = int(black_positions[0])
        last_black = int(black_positions[-1])
        if last_black - first_black < 80:
            return None

        trimmed = line[first_black : last_black + 1]
        runs = self._run_lengths(trimmed)
        if len(runs) < len(START_PATTERN_RUNS) + len(STOP_PATTERN_RUNS) + 24:
            return None

        start_idx = self._locate_pattern(
            runs,
            START_PATTERN_RUNS,
            start=0,
            end=max(len(runs) // 3, len(START_PATTERN_RUNS)),
            from_left=True,
        )
        stop_idx = self._locate_pattern(
            runs,
            STOP_PATTERN_RUNS,
            start=max(0, (2 * len(runs)) // 3),
            end=len(runs),
            from_left=False,
        )
        if start_idx is None or stop_idx is None:
            return None

        min_stop = start_idx + len(START_PATTERN_RUNS) + 16
        if stop_idx <= min_stop:
            return None

        cumulative = np.cumsum([0, *runs])
        start_pattern_width = float(sum(runs[start_idx : start_idx + len(START_PATTERN_RUNS)]))
        stop_pattern_width = float(sum(runs[stop_idx : stop_idx + len(STOP_PATTERN_RUNS)]))
        module_width = (start_pattern_width / MODULES_IN_CODEWORD + stop_pattern_width / MODULES_IN_STOP_PATTERN) / 2.0
        if module_width <= 0:
            return None

        start_x = first_black + int(cumulative[start_idx])
        stop_x = first_black + int(cumulative[stop_idx])
        data_span = stop_x - (start_x + start_pattern_width)
        if data_span < module_width * MODULES_IN_CODEWORD * 2:
            return None

        return {
            "y": y,
            "start_x": float(start_x),
            "stop_x": float(stop_x),
            "module_width": float(module_width),
            "start_pattern_width": start_pattern_width,
            "stop_pattern_width": stop_pattern_width,
        }

    def _find_row_bands(self, binary: np.ndarray) -> list[tuple[int, int]]:
        dark_ratio = (binary == 0).mean(axis=1)
        threshold = max(0.08, float(np.percentile(dark_ratio, 55)))
        mask = dark_ratio > threshold
        indices = np.flatnonzero(mask)
        if indices.size == 0:
            return []

        groups: list[tuple[int, int]] = []
        start = int(indices[0])
        prev = int(indices[0])
        for idx in indices[1:]:
            idx = int(idx)
            if idx - prev > 2:
                groups.append((start, prev))
                start = idx
            prev = idx
        groups.append((start, prev))
        return [group for group in groups if group[1] - group[0] >= 1]

    def _sample_scanlines(self, y0: int, y1: int, height: int) -> list[int]:
        span = max(y1 - y0 + 1, 1)
        step = 1 if span <= 12 else 2
        ys = list(range(max(y0, 0), min(y1 + 1, height), step))
        if not ys:
            ys = [min(max((y0 + y1) // 2, 0), height - 1)]
        return ys

    def _decode_row_hypotheses(
        self,
        line: np.ndarray,
        row_index: int,
        geometry: dict | None,
        scan_y: int,
    ) -> list[dict]:
        if line.max() == 0:
            return []

        black_positions = np.flatnonzero(line > 0)
        first_black = int(black_positions[0])
        last_black = int(black_positions[-1])
        if last_black - first_black < 80:
            return []

        trimmed = line[first_black : last_black + 1]
        runs = self._run_lengths(trimmed)
        if len(runs) < len(START_PATTERN_RUNS) + len(STOP_PATTERN_RUNS) + 24:
            return []

        start_idx = self._locate_guided_pattern(
            runs,
            START_PATTERN_RUNS,
            first_black,
            geometry,
            scan_y,
            side="start",
        )
        stop_idx = self._locate_guided_pattern(
            runs,
            STOP_PATTERN_RUNS,
            first_black,
            geometry,
            scan_y,
            side="stop",
        )
        if start_idx is None or stop_idx is None:
            return []
        min_stop = start_idx + len(START_PATTERN_RUNS) + 16
        if stop_idx <= min_stop:
            stop_idx = self._locate_pattern(
                runs,
                STOP_PATTERN_RUNS,
                start=min_stop,
                end=len(runs),
                from_left=False,
            )
        if stop_idx is None or stop_idx <= min_stop:
            return []

        start_run_width = sum(runs[start_idx : start_idx + len(START_PATTERN_RUNS)])
        stop_run_width = sum(runs[stop_idx : stop_idx + len(STOP_PATTERN_RUNS)])
        module_width = (start_run_width / MODULES_IN_CODEWORD + stop_run_width / MODULES_IN_STOP_PATTERN) / 2.0
        if module_width <= 0:
            return []

        start_offset = sum(runs[: start_idx + len(START_PATTERN_RUNS)])
        stop_offset = sum(runs[:stop_idx])
        between = runs[start_idx + len(START_PATTERN_RUNS) : stop_idx]
        if len(between) < 24:
            return []

        payload_width = stop_offset - start_offset
        estimated_codewords = max(int(round(payload_width / (module_width * MODULES_IN_CODEWORD))), 0)
        if estimated_codewords < 3:
            return []

        hypotheses: list[dict] = []
        payload_bits = trimmed[start_offset:stop_offset]
        structured_hypothesis = self._decode_structured_row(
            between,
            payload_bits,
            estimated_codewords,
            row_index,
        )
        if structured_hypothesis is not None:
            hypotheses.append(structured_hypothesis)
        for total_codewords in range(max(3, estimated_codewords - 2), estimated_codewords + 3):
            chunk_decoded = self._decode_codeword_chunks(between, total_codewords)
            if len(chunk_decoded) >= 3:
                hypothesis = self._build_row_payload(chunk_decoded, row_index, "chunk")
                if hypothesis is not None:
                    hypotheses.append(hypothesis)

            for shift in (-0.5, -0.25, 0.0, 0.25, 0.5):
                module_decoded = self._decode_codewords_by_modules_once(payload_bits, total_codewords, shift)
                if len(module_decoded) < 3:
                    continue
                hypothesis = self._build_row_payload(module_decoded, row_index, f"modules:{shift}")
                if hypothesis is not None:
                    hypotheses.append(hypothesis)

        hypotheses.sort(key=self._row_payload_score, reverse=True)
        return hypotheses[:8]

    def _decode_structured_row(
        self,
        between_runs: list[int],
        payload_bits: np.ndarray,
        estimated_codewords: int,
        row_index: int,
    ) -> dict | None:
        total_runs = len(between_runs)
        total_width = float(sum(between_runs))
        if total_runs < 24 or total_width <= 0:
            return None

        width_boundaries = np.linspace(0.0, total_width, estimated_codewords + 1)
        cumulative_width = np.cumsum([0.0, *between_runs], dtype=np.float32)
        base_edges = [int(np.searchsorted(cumulative_width, boundary, side="left")) for boundary in width_boundaries]
        base_edges[0] = 0
        base_edges[-1] = total_runs

        edge_options: list[list[int]] = [[0]]
        for edge in base_edges[1:-1]:
            candidates = sorted({max(0, min(total_runs, edge + delta)) for delta in (-1, 0, 1)})
            edge_options.append(candidates)
        edge_options.append([total_runs])

        best_payload: dict | None = None
        best_score = float("-inf")
        for edges in product(*edge_options):
            edge_list = list(edges)
            if any(edge_list[idx] >= edge_list[idx + 1] for idx in range(len(edge_list) - 1)):
                continue

            decoded: list[dict] = []
            valid = True
            for idx in range(estimated_codewords):
                start_run = edge_list[idx]
                end_run = edge_list[idx + 1]
                if end_run <= start_run:
                    valid = False
                    break
                raw_chunk = between_runs[start_run:end_run]
                chunk = self._normalize_run_chunk(raw_chunk)
                if chunk is None:
                    valid = False
                    break
                symbol, codeword, bucket = decode_module_counts(chunk)
                if codeword < 0:
                    valid = False
                    break
                decoded.append({"symbol": symbol, "value": codeword, "bucket": bucket})

            if not valid:
                continue

            payload = self._build_row_payload(decoded, row_index, "structured")
            if payload is None:
                continue
            if payload["left_row_number"] != payload["right_row_number"]:
                continue

            score = self._row_payload_score(payload)
            if payload["data"]:
                first = payload["data"][0]
                if 1 <= first <= len(payload["data"]) * estimated_codewords:
                    score += 20.0
                else:
                    score -= 10.0
            if score > best_score:
                best_score = score
                best_payload = payload

        return best_payload

    def _locate_guided_pattern(
        self,
        runs: list[int],
        expected: list[int],
        first_black: int,
        geometry: dict | None,
        scan_y: int,
        *,
        side: str,
    ) -> int | None:
        default_start = 0 if side == "start" else max(0, (2 * len(runs)) // 3)
        default_end = max(len(runs) // 3, len(expected)) if side == "start" else len(runs)
        default = self._locate_pattern(
            runs,
            expected,
            start=default_start,
            end=default_end,
            from_left=(side == "start"),
        )
        if geometry is None:
            return default

        coeffs = geometry["start_coeffs"] if side == "start" else geometry["stop_coeffs"]
        target_x = float(np.polyval(coeffs, scan_y))
        cumulative = np.cumsum([0, *runs])
        window = len(expected)
        best_idx: int | None = None
        best_score = float("inf")
        for idx in range(0, len(runs) - window + 1):
            error = match_run_pattern(runs[idx : idx + window], expected)
            if error >= 0.08:
                continue
            x_pos = first_black + float(cumulative[idx])
            distance = abs(x_pos - target_x)
            score = error * 100.0 + distance / max(geometry["module_width"], 1.0)
            if score < best_score:
                best_score = score
                best_idx = idx

        return best_idx if best_idx is not None else default

    def _build_row_payload(self, decoded: list[dict], row_index: int, source: str) -> dict | None:
        if len(decoded) < 3:
            return None
        left = decoded[0]
        right = decoded[-1]
        data = [entry["value"] for entry in decoded[1:-1]]
        left_row_number = (left["value"] // 30) * 3 + left["bucket"] // 3
        right_row_number = (right["value"] // 30) * 3 + right["bucket"] // 3
        row_number = left_row_number if left_row_number >= 0 else right_row_number
        confidence = self._decoded_confidence(decoded, source, left_row_number, right_row_number)
        indicator_hints = self._row_indicator_hints(left, right)
        return {
            "row_index": row_index,
            "row_number": row_number,
            "left_row_number": left_row_number,
            "right_row_number": right_row_number,
            "left": left,
            "right": right,
            "data": data,
            "decoded": decoded,
            "source": source,
            "confidence": confidence,
            "indicator_hints": indicator_hints,
        }

    def _row_payload_score(self, payload: dict) -> float:
        decoded = payload["decoded"]
        left_row = payload["left_row_number"]
        right_row = payload["right_row_number"]
        agreement_penalty = abs(left_row - right_row)
        data_bonus = len(payload["data"]) * 10
        left_indicator_bonus = 4 if payload["left"]["value"] % 30 < 30 else 0
        right_indicator_bonus = 4 if payload["right"]["value"] % 30 < 30 else 0
        hint_bonus = self._indicator_hint_score(payload)
        return float(
            data_bonus
            + left_indicator_bonus
            + right_indicator_bonus
            + payload.get("confidence", 0.0) * 5
            + hint_bonus
            - agreement_penalty
        )

    def _row_indicator_hints(self, left: dict, right: dict) -> dict:
        hints: dict[str, list[int]] = {
            "column_count": [],
            "row_upper": [],
            "row_lower": [],
            "error_correction_level": [],
        }
        for entry, adjust in ((left, 0), (right, 2)):
            row_indicator_value = entry["value"] % 30
            codeword_row_number = ((entry["value"] // 30) * 3 + entry["bucket"] // 3) + adjust
            mod = codeword_row_number % 3
            if mod == 0:
                hints["row_upper"].append(row_indicator_value * 3 + 1)
            elif mod == 1:
                hints["error_correction_level"].append(row_indicator_value // 3)
                hints["row_lower"].append(row_indicator_value % 3)
            else:
                hints["column_count"].append(row_indicator_value + 1)
        return hints

    def _indicator_hint_score(self, payload: dict) -> float:
        hints = payload.get("indicator_hints", {})
        data_len = len(payload["data"])
        score = 0.0
        column_hints = hints.get("column_count", [])
        if column_hints:
            best_column = min(column_hints, key=lambda value: abs(value - data_len))
            if 1 <= best_column <= data_len + 1:
                score += 12.0
            elif best_column <= data_len + 3:
                score += 4.0
            else:
                score -= min((best_column - data_len) * 2.0, 20.0)
        ec_hints = hints.get("error_correction_level", [])
        if ec_hints:
            score += 4.0 if all(0 <= value <= 8 for value in ec_hints) else -10.0
        row_upper_hints = hints.get("row_upper", [])
        if row_upper_hints:
            plausible = sum(1 for value in row_upper_hints if 3 <= value <= 90)
            score += plausible * 3.0
        return score

    def _decoded_confidence(
        self,
        decoded: list[dict],
        source: str,
        left_row_number: int,
        right_row_number: int,
    ) -> float:
        confidence = float(len(decoded))
        if source.startswith("modules:"):
            confidence += 0.5
        if abs(left_row_number - right_row_number) == 0:
            confidence += 2.0
        elif abs(left_row_number - right_row_number) == 1:
            confidence += 0.5
        return confidence

    def _decode_codeword_chunks(self, between: list[int], codeword_count: int) -> list[dict]:
        if codeword_count < 1:
            return []
        total_width = float(sum(between))
        if total_width <= 0:
            return []
        cumulative = np.cumsum([0.0, *between], dtype=np.float32)
        decoded: list[dict] = []
        for idx in range(codeword_count):
            start_target = (idx * total_width) / codeword_count
            end_target = ((idx + 1) * total_width) / codeword_count
            start = int(np.searchsorted(cumulative, start_target, side="left"))
            end = int(np.searchsorted(cumulative, end_target, side="left"))
            start = min(max(start, 0), len(between))
            end = min(max(end, start + 1), len(between))
            if end <= start:
                continue
            raw_chunk = between[start:end]
            chunk = self._normalize_run_chunk(raw_chunk)
            if chunk is None:
                continue
            symbol, codeword, bucket = decode_module_counts(chunk)
            if codeword < 0:
                continue
            decoded.append({"symbol": symbol, "value": codeword, "bucket": bucket})
        return decoded

    def _decode_codewords_by_modules(
        self,
        payload_bits: np.ndarray,
        codeword_count: int,
    ) -> list[dict]:
        if payload_bits.size == 0 or codeword_count < 1:
            return []
        best: list[dict] = []
        for count in {max(3, codeword_count - 1), codeword_count, codeword_count + 1}:
            for shift in (-0.5, -0.25, 0.0, 0.25, 0.5):
                decoded = self._decode_codewords_by_modules_once(payload_bits, count, shift)
                if self._decode_score(decoded) > self._decode_score(best):
                    best = decoded
        return best

    def _normalize_run_chunk(self, runs: list[int]) -> list[int] | None:
        if not runs:
            return None
        if len(runs) == 8:
            return runs
        if len(runs) < 8:
            return None

        # Merge adjacent runs until we get the expected 8 bar/space counts.
        merged = [float(value) for value in runs]
        while len(merged) > 8:
            pair_idx = min(range(len(merged) - 1), key=lambda i: merged[i] + merged[i + 1])
            merged[pair_idx] += merged[pair_idx + 1]
            del merged[pair_idx + 1]
        return [max(int(round(value)), 1) for value in merged]

    def _decode_codewords_by_modules_once(
        self,
        payload_bits: np.ndarray,
        codeword_count: int,
        shift_modules: float,
    ) -> list[dict]:
        module_count = codeword_count * 17
        sampled_bits = []
        for idx in range(module_count):
            start_f = (idx + shift_modules) * payload_bits.size / module_count
            end_f = (idx + 1 + shift_modules) * payload_bits.size / module_count
            start = int(round(start_f))
            end = int(round(end_f))
            start = min(max(start, 0), payload_bits.size - 1)
            end = min(max(end, start + 1), payload_bits.size)
            window = payload_bits[start:end]
            sampled_bits.append(1 if np.mean(window) >= 0.5 else 0)

        decoded: list[dict] = []
        for idx in range(codeword_count):
            bits = sampled_bits[idx * 17 : (idx + 1) * 17]
            runs = self._bits_to_runs(bits)
            normalized = self._normalize_run_chunk(runs)
            if normalized is None:
                continue
            symbol, codeword, bucket = decode_module_counts(normalized)
            if codeword < 0:
                continue
            decoded.append({"symbol": symbol, "value": codeword, "bucket": bucket})
        return decoded

    def _choose_better_decode(self, a: list[dict], b: list[dict]) -> list[dict]:
        return a if self._decode_score(a) >= self._decode_score(b) else b

    def _decode_score(self, decoded: list[dict]) -> float:
        if len(decoded) < 3:
            return float(len(decoded))
        left = decoded[0]
        right = decoded[-1]
        left_row = (left["value"] // 30) * 3 + left["bucket"] // 3
        right_row = (right["value"] // 30) * 3 + right["bucket"] // 3
        agreement_penalty = abs(left_row - right_row)
        return float(len(decoded) * 10 - agreement_penalty)

    def _bits_to_runs(self, bits: list[int]) -> list[int]:
        if not bits:
            return []
        runs: list[int] = []
        current = bits[0]
        length = 1
        for bit in bits[1:]:
            if bit == current:
                length += 1
            else:
                runs.append(length)
                current = bit
                length = 1
        runs.append(length)
        return runs

    def _run_lengths(self, line: np.ndarray) -> list[int]:
        runs: list[int] = []
        current = int(line[0])
        length = 1
        for bit in line[1:]:
            bit = int(bit)
            if bit == current:
                length += 1
            else:
                runs.append(length)
                current = bit
                length = 1
        runs.append(length)
        return runs

    def _locate_pattern(
        self,
        runs: list[int],
        expected: list[int],
        *,
        start: int,
        end: int,
        from_left: bool,
    ) -> int | None:
        window = len(expected)
        best_idx: int | None = None
        best_error = 0.02
        start = max(start, 0)
        end = min(end, len(runs))
        if end - start < window:
            return None
        iterator = range(start, end - window + 1)
        if not from_left:
            iterator = range(end - window, start - 1, -1)
        for idx in iterator:
            error = match_run_pattern(runs[idx : idx + window], expected)
            if error < best_error:
                best_error = error
                best_idx = idx
                if error < 0.005:
                    break
        return best_idx

    def _infer_metadata(self, row_payloads: list[dict]) -> dict:
        row_payloads.sort(
            key=lambda payload: payload.get("normalized_row_number", payload["row_number"]),
        )
        column_votes: dict[int, float] = {}
        row_count_upper_votes: dict[int, float] = {}
        row_count_lower_votes: dict[int, float] = {}
        ec_votes: dict[int, float] = {}
        observed_length_votes: dict[int, float] = {}

        for payload in row_payloads:
            weight = max(payload.get("confidence", 1.0), 1.0)
            observed_length_votes[len(payload["data"])] = observed_length_votes.get(len(payload["data"]), 0.0) + weight
            for side, adjust in (("left", 0), ("right", 2)):
                entry = payload[side]
                row_indicator_value = entry["value"] % 30
                codeword_row_number = ((entry["value"] // 30) * 3 + entry["bucket"] // 3) + adjust
                mod = codeword_row_number % 3
                if mod == 0:
                    key = row_indicator_value * 3 + 1
                    row_count_upper_votes[key] = row_count_upper_votes.get(key, 0.0) + weight
                elif mod == 1:
                    ec_votes[row_indicator_value // 3] = ec_votes.get(row_indicator_value // 3, 0.0) + weight
                    row_count_lower_votes[row_indicator_value % 3] = (
                        row_count_lower_votes.get(row_indicator_value % 3, 0.0) + weight
                    )
                elif mod == 2:
                    column_votes[row_indicator_value + 1] = column_votes.get(row_indicator_value + 1, 0.0) + weight

        if not column_votes:
            raise ValueError("Could not infer barcode column count from row indicators.")

        voted_column_count = max(column_votes, key=column_votes.get)
        observed_max_length = max(observed_length_votes, default=0)
        observed_mode_length = max(observed_length_votes, key=observed_length_votes.get) if observed_length_votes else 0
        if voted_column_count > observed_max_length + 1 or voted_column_count <= 0:
            column_count = observed_mode_length or observed_max_length or voted_column_count
        else:
            column_count = voted_column_count

        row_upper = max(row_count_upper_votes, key=row_count_upper_votes.get) if row_count_upper_votes else 0
        row_lower = max(row_count_lower_votes, key=row_count_lower_votes.get) if row_count_lower_votes else 0
        ec_level = max(ec_votes, key=ec_votes.get) if ec_votes else 0
        inferred_row_count = row_upper + row_lower if row_upper or row_lower else 0
        observed_row_numbers = sorted(
            {
                p.get("normalized_row_number", p["row_number"])
                for p in row_payloads
                if p.get("normalized_row_number", p["row_number"]) >= 0
            }
        )
        observed_row_count = len(observed_row_numbers)
        if inferred_row_count <= 0 or observed_row_count == 0:
            row_count = observed_row_count
        else:
            row_count = min(inferred_row_count, observed_row_count)

        if row_count <= 0:
            raise ValueError("Could not infer barcode row count from row indicators.")

        row_mapping = {raw: idx for idx, raw in enumerate(observed_row_numbers[:row_count])}
        filtered = []
        for payload in row_payloads:
            raw_row_number = payload.get("normalized_row_number", payload["row_number"])
            normalized = row_mapping.get(raw_row_number)
            if normalized is None or normalized >= row_count:
                continue
            if len(payload["data"]) < max(column_count - 1, 1):
                continue
            clone = dict(payload)
            clone["row_number"] = normalized
            filtered.append(clone)
        if not filtered:
            raise ValueError("No rows survived row-number filtering.")
        row_payloads[:] = filtered

        return {
            "column_count": column_count,
            "row_count": row_count,
            "error_correction_level": ec_level,
        }

    def _collect_codewords(self, row_payloads: list[dict], metadata: dict) -> list[int]:
        column_count = metadata["column_count"]
        row_count = metadata["row_count"]
        grouped: dict[int, list[dict]] = {}
        for payload in row_payloads:
            row_number = payload["row_number"]
            if row_number < 0 or row_number >= row_count:
                continue
            if len(payload["data"]) < max(column_count - 1, 1):
                continue
            grouped.setdefault(row_number, []).append(payload)

        if not grouped:
            raise ValueError("No consistent rows remain after metadata filtering.")

        selected_rows = self._select_row_representatives(grouped, column_count, row_count)
        matrix: dict[int, list[list[int]]] = {}

        for payload in selected_rows:
            row_number = payload["row_number"]
            if row_number < 0 or row_number >= row_count:
                continue
            row_data = payload["data"]
            row_slots = matrix.setdefault(row_number, [[] for _ in range(column_count)])
            for col_idx, value in enumerate(row_data[:column_count]):
                row_slots[col_idx].append(value)

        codewords: list[int] = []
        missing_cells = 0
        for row_number in range(row_count):
            if row_number not in matrix:
                missing_cells += column_count
                codewords.extend([0] * column_count)
                continue
            for values in matrix[row_number]:
                if not values:
                    missing_cells += 1
                    codewords.append(0)
                    continue
                codewords.append(self._majority_vote(values))

        if missing_cells >= len(codewords):
            raise ValueError("Barcode matrix is too incomplete to decode.")
        metadata["missing_cells"] = missing_cells
        return codewords

    def _select_row_representatives(
        self,
        grouped: dict[int, list[dict]],
        column_count: int,
        row_count: int,
    ) -> list[dict]:
        ordered_rows = []
        for row_number in range(row_count):
            candidates = grouped.get(row_number, [])
            ranked = sorted(candidates, key=self._row_payload_score, reverse=True)[:3]
            ordered_rows.append(ranked if ranked else [None])

        combo_limit = 4096
        best_combo: tuple[float, list[dict]] | None = None
        for combo in islice(product(*ordered_rows), combo_limit):
            rows = [payload for payload in combo if payload is not None]
            if not rows:
                continue
            codewords = []
            for row_number in range(row_count):
                payload = combo[row_number]
                if payload is None:
                    codewords.extend([0] * column_count)
                    continue
                row_data = payload["data"][:column_count]
                if len(row_data) < column_count:
                    row_data = row_data + [0] * (column_count - len(row_data))
                codewords.extend(row_data)

            score = self._codeword_stream_score(codewords) + sum(self._row_payload_score(row) for row in rows)
            if combo[0] is not None and combo[0]["data"]:
                first_data = combo[0]["data"][0]
                if 1 <= first_data <= len(codewords):
                    score += 120.0 - first_data
                else:
                    score -= 60.0
            for payload in rows:
                if not payload["data"]:
                    continue
                early_controls = sum(
                    1
                    for value in payload["data"][: min(2, len(payload["data"]))]
                    if value in {921, 922, 923, 924, 925, 926, 927, 928}
                )
                score -= early_controls * 25.0
                if len(payload["data"]) >= column_count:
                    score += 8.0
                score -= abs(len(payload["data"]) - column_count) * 4.0
            score -= sum(1 for value in codewords if value == 0) * 2.0
            if best_combo is None or score > best_combo[0]:
                best_combo = (score, rows)

        if best_combo is None:
            return [candidates[0] for candidates in ordered_rows if candidates and candidates[0] is not None]
        return best_combo[1]

    def _apply_error_correction(
        self,
        codewords: list[int],
        metadata: dict,
    ) -> tuple[list[int], int]:
        ec_level = int(metadata.get("error_correction_level", 0))
        num_ec_codewords = 2 << ec_level
        if num_ec_codewords <= 0 or len(codewords) <= num_ec_codewords:
            return codewords, 0

        corrected = codewords.copy()
        try:
            errors = ErrorCorrection().decode(corrected, num_ec_codewords)
        except ChecksumError:
            return codewords, 0
        return corrected, errors

    def _fallback_metadata(self, row_payloads: list[dict]) -> dict:
        best_by_band: dict[int, dict] = {}
        for payload in row_payloads:
            band_index = payload.get("band_index", payload["row_index"])
            current = best_by_band.get(band_index)
            if current is None or self._row_payload_score(payload) > self._row_payload_score(current):
                best_by_band[band_index] = payload

        ordered = [best_by_band[idx] for idx in sorted(best_by_band)]
        column_count = max((len(payload["data"]) for payload in ordered), default=0)
        if column_count == 0:
            raise ValueError("Fallback metadata could not infer any data columns.")

        return {
            "column_count": column_count,
            "row_count": len(ordered),
            "error_correction_level": 0,
            "fallback": True,
        }

    def _collect_codewords_fallback(self, row_payloads: list[dict], metadata: dict) -> list[int]:
        best_by_band: dict[int, dict] = {}
        for payload in row_payloads:
            band_index = payload.get("band_index", payload["row_index"])
            current = best_by_band.get(band_index)
            if current is None or self._row_payload_score(payload) > self._row_payload_score(current):
                best_by_band[band_index] = payload

        column_count = metadata["column_count"]
        codewords: list[int] = []
        for band_index in sorted(best_by_band):
            row_data = best_by_band[band_index]["data"][:column_count]
            if len(row_data) < column_count:
                row_data = row_data + [0] * (column_count - len(row_data))
            codewords.extend(row_data)

        if not codewords:
            raise ValueError("Fallback matrix assembly produced no codewords.")
        return codewords

    def _decode_via_fallback_search(
        self,
        row_payloads: list[dict],
    ) -> tuple[str, list[int], dict, int]:
        grouped: dict[int, list[dict]] = {}
        for payload in row_payloads:
            group_key = payload["row_number"] if payload["row_number"] >= 0 else payload.get("band_index", payload["row_index"])
            grouped.setdefault(group_key, []).append(payload)

        ordered_groups: list[list[dict]] = []
        for band_index in sorted(grouped):
            unique: dict[tuple[int, int, int, int], dict] = {}
            for payload in sorted(grouped[band_index], key=self._row_payload_score, reverse=True):
                key = (
                    payload["row_number"],
                    payload["left"]["value"],
                    payload["right"]["value"],
                    len(payload["data"]),
                )
                if key not in unique:
                    unique[key] = payload
                if len(unique) >= 2:
                    break
            ordered_groups.append(list(unique.values()))

        candidate_combos: list[tuple[float, tuple[dict, ...]]] = []
        for combo in product(*ordered_groups):
            candidate_combos.append((self._combo_structural_score(combo), combo))
        candidate_combos.sort(key=lambda item: item[0], reverse=True)

        best_result: tuple[float, str, list[int], dict, int] | None = None
        for _, combo in candidate_combos[:4]:
            metadata = {
                "column_count": max(len(payload["data"]) for payload in combo),
                "row_count": len(combo),
                "error_correction_level": 0,
                "fallback": True,
            }
            codewords = self._assemble_combo_codewords(combo, metadata["column_count"])
            corrected_codewords, corrected_errors = self._apply_error_correction(codewords, metadata)
            try:
                text = decode_codewords(corrected_codewords)
            except Exception:
                continue
            score = self._decoded_text_score(text) + self._codeword_stream_score(corrected_codewords)
            if best_result is None or score > best_result[0]:
                best_result = (score, text, corrected_codewords, metadata, corrected_errors)

        if best_result is None:
            metadata = self._fallback_metadata(row_payloads)
            codewords = self._collect_codewords_fallback(row_payloads, metadata)
            corrected_codewords, corrected_errors = self._apply_error_correction(codewords, metadata)
            text = decode_codewords(corrected_codewords)
            return text, corrected_codewords, metadata, corrected_errors

        _, text, codewords, metadata, corrected_errors = best_result
        return text, codewords, metadata, corrected_errors

    def _assemble_combo_codewords(self, combo: tuple[dict, ...], column_count: int) -> list[int]:
        codewords: list[int] = []
        for payload in combo:
            row_data = payload["data"][:column_count]
            if len(row_data) < column_count:
                row_data = row_data + [0] * (column_count - len(row_data))
            codewords.extend(row_data)
        return codewords

    def _decoded_text_score(self, text: str) -> float:
        if not text:
            return float("-inf")
        printable = sum(1 for ch in text if ch.isprintable())
        alnum = sum(1 for ch in text if ch.isalnum())
        controls = sum(1 for ch in text if not ch.isprintable() or ord(ch) < 9)
        spaces = text.count(" ")
        longest_repeat = max((text.count(ch) for ch in set(text)), default=0)
        return float(printable * 2 + alnum + spaces - controls * 5 - longest_repeat * 0.2)

    def _codeword_stream_score(self, codewords: list[int]) -> float:
        if not codewords:
            return float("-inf")
        score = 0.0
        first = codewords[0]
        if 1 <= first <= len(codewords):
            score += 25.0
            if first >= len(codewords) // 2:
                score += 5.0
        else:
            score -= min(abs(first - len(codewords)), 50)
        zero_count = sum(1 for codeword in codewords if codeword == 0)
        score -= zero_count * 1.5
        return score

    def _combo_structural_score(self, combo: tuple[dict, ...]) -> float:
        row_scores = sum(self._row_payload_score(payload) for payload in combo)
        row_numbers = [payload["row_number"] for payload in combo]
        monotonic_penalty = 0
        for prev, curr in zip(row_numbers, row_numbers[1:], strict=False):
            if curr < prev:
                monotonic_penalty += prev - curr
        data_lengths = [len(payload["data"]) for payload in combo]
        max_len = max(data_lengths) if data_lengths else 0
        consistency_penalty = max_len - min(data_lengths) if data_lengths else 0
        padding_penalty = sum(max_len - length for length in data_lengths)
        fullness_bonus = sum(data_lengths) * 4
        return float(
            row_scores
            + fullness_bonus
            - monotonic_penalty * 2
            - consistency_penalty * 4
            - padding_penalty * 6
        )

    def _majority_vote(self, values: list[int]) -> int:
        counts: dict[int, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        return max(counts, key=counts.get)

    def _column_transition_score(self, binary: np.ndarray) -> float:
        norm = (binary > 0).astype(np.uint8)
        transitions = np.abs(np.diff(norm, axis=1)).sum(axis=1)
        return float(np.median(transitions) / max(binary.shape[1], 1) * 100.0)
