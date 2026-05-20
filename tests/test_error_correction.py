from __future__ import annotations

from pdf417_vision.decoder.error_correction import ErrorCorrection, ModulusGF


def test_modulus_gf_roundtrip() -> None:
    gf = ModulusGF(929, 3)
    value = 57
    assert gf.multiply(value, gf.inverse(value)) == 1


def test_error_correction_accepts_clean_sequence() -> None:
    decoder = ErrorCorrection()
    codewords = [0, 0]
    corrected = decoder.decode(codewords, 2)
    assert corrected == 0
