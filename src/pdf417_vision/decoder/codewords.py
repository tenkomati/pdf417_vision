from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
from typing import Iterable

import numpy as np

from .tables import CODEWORD_TABLE, SYMBOL_TABLE

MODULES_IN_CODEWORD = 17
BARS_IN_MODULE = 8
MODULES_IN_STOP_PATTERN = 18
START_PATTERN = 0x1FEA8
STOP_PATTERN = 0x3FA29


def _pattern_to_counts(pattern: int) -> list[int]:
    bits = f"{pattern:b}"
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


START_PATTERN_RUNS = _pattern_to_counts(START_PATTERN)
STOP_PATTERN_RUNS = _pattern_to_counts(STOP_PATTERN)


@lru_cache(maxsize=1)
def _ratio_table() -> np.ndarray:
    ratios = np.zeros((len(SYMBOL_TABLE), BARS_IN_MODULE), dtype=np.float32)
    for idx, symbol in enumerate(SYMBOL_TABLE):
        current_symbol = symbol
        current_bit = current_symbol & 0x1
        for run_idx in range(BARS_IN_MODULE):
            size = 0.0
            while (current_symbol & 0x1) == current_bit:
                size += 1.0
                current_symbol >>= 1
            current_bit = current_symbol & 0x1
            ratios[idx, BARS_IN_MODULE - run_idx - 1] = size / MODULES_IN_CODEWORD
    return ratios


@lru_cache(maxsize=1)
def _symbol_to_codeword_map() -> dict[int, int]:
    mapping: dict[int, int] = {}
    for symbol, codeword in zip(SYMBOL_TABLE, CODEWORD_TABLE, strict=True):
        mapping[symbol] = (codeword - 1) % 929
    return mapping


def match_run_pattern(observed: Iterable[float], expected: Iterable[float]) -> float:
    obs = np.asarray(list(observed), dtype=np.float32)
    exp = np.asarray(list(expected), dtype=np.float32)
    if obs.size != exp.size or obs.sum() <= 0 or exp.sum() <= 0:
        return float("inf")
    obs = obs / obs.sum()
    exp = exp / exp.sum()
    return float(np.square(obs - exp).mean())


def decode_module_counts(module_counts: list[int]) -> tuple[int, int, int]:
    sampled = _sample_bit_counts(module_counts)
    symbol = _decoded_symbol(sampled)
    if symbol == -1:
        symbol = _closest_symbol(module_counts)
    codeword = _symbol_to_codeword_map().get(symbol, -1)
    bucket = _codeword_bucket(module_counts)
    return symbol, codeword, bucket


def _sample_bit_counts(module_counts: list[int]) -> list[int]:
    bit_count_sum = float(sum(module_counts))
    result = [0] * BARS_IN_MODULE
    bit_count_index = 0
    sum_previous_bits = 0.0
    for idx in range(MODULES_IN_CODEWORD):
        sample_index = bit_count_sum / (2 * MODULES_IN_CODEWORD) + (
            idx * bit_count_sum
        ) / MODULES_IN_CODEWORD
        if (
            bit_count_index < len(module_counts) - 1
            and sum_previous_bits + module_counts[bit_count_index] <= sample_index
        ):
            sum_previous_bits += module_counts[bit_count_index]
            bit_count_index += 1
        result[bit_count_index] += 1
    return result


def _decoded_symbol(module_counts: list[int]) -> int:
    value = 0
    for idx, count in enumerate(module_counts):
        bit = 1 if idx % 2 == 0 else 0
        for _ in range(count):
            value = (value << 1) | bit
    masked = value & 0x3FFFF
    idx = bisect_left(SYMBOL_TABLE, masked)
    if idx >= len(SYMBOL_TABLE) or SYMBOL_TABLE[idx] != masked:
        return -1
    return masked


def _closest_symbol(module_counts: list[int]) -> int:
    total = sum(module_counts)
    if total <= 0:
        return -1
    ratios = np.asarray(module_counts, dtype=np.float32) / float(total)
    table = _ratio_table()
    errors = np.square(table - ratios).sum(axis=1)
    return SYMBOL_TABLE[int(np.argmin(errors))]


def _codeword_bucket(module_counts: list[int]) -> int:
    return (
        module_counts[0]
        - module_counts[2]
        + module_counts[4]
        - module_counts[6]
        + 9
    ) % 9
