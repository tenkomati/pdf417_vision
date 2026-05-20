from __future__ import annotations

from pdf417_vision.decoder.compaction import decode_codewords


def test_decode_simple_alpha_text() -> None:
    assert decode_codewords([2, 218]) == "HI"


def test_decode_text_with_space() -> None:
    assert decode_codewords([2, 26]) == "A "
