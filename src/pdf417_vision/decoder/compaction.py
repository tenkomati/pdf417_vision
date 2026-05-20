from __future__ import annotations

from enum import Enum, auto


TEXT_COMPACTION_MODE_LATCH = 900
BYTE_COMPACTION_MODE_LATCH = 901
NUMERIC_COMPACTION_MODE_LATCH = 902
MODE_SHIFT_TO_BYTE_COMPACTION_MODE = 913
BYTE_COMPACTION_MODE_LATCH_6 = 924
ECI_USER_DEFINED = 925
ECI_GENERAL_PURPOSE = 926
ECI_CHARSET = 927
BEGIN_MACRO_PDF417_CONTROL_BLOCK = 928
BEGIN_MACRO_PDF417_OPTIONAL_FIELD = 923
MACRO_PDF417_TERMINATOR = 922
READER_INITIALIZATION = 921
MAX_NUMERIC_CODEWORDS = 15

PL = 25
LL = 27
AS = 27
ML = 28
AL = 28
PS = 29
PAL = 29

PUNCT_CHARS = list(";<>@[\\]_`~!\r\t,:\n-.$/\"|*()?{}'")
MIXED_CHARS = list("0123456789&\r\t,:#-.$/+%*=^")
EXP900 = [900**i for i in range(16)]


class Mode(Enum):
    ALPHA = auto()
    LOWER = auto()
    MIXED = auto()
    PUNCT = auto()
    ALPHA_SHIFT = auto()
    PUNCT_SHIFT = auto()


def decode_codewords(codewords: list[int]) -> str:
    if not codewords:
        raise ValueError("No codewords to decode.")

    count = codewords[0]
    if count <= 0 or count > len(codewords):
        if codewords[0] > len(codewords) + 2:
            raise ValueError("Invalid symbol length descriptor.")
        count = len(codewords)

    segment = codewords[:count]
    if any(codeword < 0 or codeword > 928 for codeword in segment):
        raise ValueError("Codeword stream contains out-of-range values.")
    if sum(1 for codeword in segment if codeword == 0) > max(count // 2, 2):
        raise ValueError("Codeword stream contains too many missing values.")

    result: list[str] = []
    index = 2 if count > 1 and codewords[1] == READER_INITIALIZATION else 1
    index = _text_compaction(codewords, index, result, count)
    while index < count:
        code = codewords[index]
        index += 1

        if code == TEXT_COMPACTION_MODE_LATCH:
            index = _text_compaction(codewords, index, result, count)
        elif code in (BYTE_COMPACTION_MODE_LATCH, BYTE_COMPACTION_MODE_LATCH_6):
            index = _byte_compaction(code, codewords, index, result, count)
        elif code == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
            if index < count:
                result.append(chr(codewords[index]))
                index += 1
        elif code == NUMERIC_COMPACTION_MODE_LATCH:
            index = _numeric_compaction(codewords, index, result, count)
        elif code in (
            BEGIN_MACRO_PDF417_CONTROL_BLOCK,
            BEGIN_MACRO_PDF417_OPTIONAL_FIELD,
            MACRO_PDF417_TERMINATOR,
        ):
            raise ValueError("Macro PDF417 blocks are not supported yet.")
        elif code == ECI_CHARSET:
            index += 1
        elif code == ECI_GENERAL_PURPOSE:
            index += 2
        elif code == ECI_USER_DEFINED:
            index += 1
        elif code == READER_INITIALIZATION:
            continue
        else:
            index -= 1
            index = _text_compaction(codewords, index, result, count)

    if not result:
        raise ValueError("Decoded payload is empty.")
    return "".join(result)


def _text_compaction(
    codewords: list[int],
    code_index: int,
    result: list[str],
    count: int,
) -> int:
    text_data: list[int] = []
    byte_data: list[int] = []
    end = False
    sub_mode = Mode.ALPHA

    while code_index < count and not end:
        code = codewords[code_index]
        code_index += 1

        if code < TEXT_COMPACTION_MODE_LATCH:
            text_data.extend([code // 30, code % 30])
            byte_data.extend([0, 0])
            continue

        if code == TEXT_COMPACTION_MODE_LATCH:
            text_data.append(TEXT_COMPACTION_MODE_LATCH)
            byte_data.append(0)
        elif code in (
            BYTE_COMPACTION_MODE_LATCH,
            BYTE_COMPACTION_MODE_LATCH_6,
            NUMERIC_COMPACTION_MODE_LATCH,
            BEGIN_MACRO_PDF417_CONTROL_BLOCK,
            BEGIN_MACRO_PDF417_OPTIONAL_FIELD,
            MACRO_PDF417_TERMINATOR,
            ECI_CHARSET,
            ECI_GENERAL_PURPOSE,
            ECI_USER_DEFINED,
            READER_INITIALIZATION,
        ):
            code_index -= 1
            end = True
        elif code == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
            text_data.append(MODE_SHIFT_TO_BYTE_COMPACTION_MODE)
            if code_index >= count:
                raise ValueError("Unexpected end of codewords after mode shift.")
            byte_data.append(codewords[code_index])
            code_index += 1
        else:
            code_index -= 1
            end = True

    _decode_text_compaction(text_data, byte_data, result, sub_mode)
    return code_index


def _decode_text_compaction(
    text_data: list[int],
    byte_data: list[int],
    result: list[str],
    start_mode: Mode,
) -> Mode:
    sub_mode = start_mode
    prior_to_shift_mode = start_mode
    latched_mode = start_mode

    for idx, sub_mode_ch in enumerate(text_data):
        ch = ""
        if sub_mode == Mode.ALPHA:
            if sub_mode_ch < 26:
                ch = chr(ord("A") + sub_mode_ch)
            elif sub_mode_ch == 26:
                ch = " "
            elif sub_mode_ch == LL:
                sub_mode = Mode.LOWER
                latched_mode = sub_mode
            elif sub_mode_ch == ML:
                sub_mode = Mode.MIXED
                latched_mode = sub_mode
            elif sub_mode_ch == PS:
                prior_to_shift_mode = sub_mode
                sub_mode = Mode.PUNCT_SHIFT
            elif sub_mode_ch == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
                ch = chr(byte_data[idx])
            elif sub_mode_ch == TEXT_COMPACTION_MODE_LATCH:
                sub_mode = Mode.ALPHA
                latched_mode = sub_mode
        elif sub_mode == Mode.LOWER:
            if sub_mode_ch < 26:
                ch = chr(ord("a") + sub_mode_ch)
            elif sub_mode_ch == 26:
                ch = " "
            elif sub_mode_ch == AS:
                prior_to_shift_mode = sub_mode
                sub_mode = Mode.ALPHA_SHIFT
            elif sub_mode_ch == ML:
                sub_mode = Mode.MIXED
                latched_mode = sub_mode
            elif sub_mode_ch == PS:
                prior_to_shift_mode = sub_mode
                sub_mode = Mode.PUNCT_SHIFT
            elif sub_mode_ch == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
                ch = chr(byte_data[idx])
            elif sub_mode_ch == TEXT_COMPACTION_MODE_LATCH:
                sub_mode = Mode.ALPHA
                latched_mode = sub_mode
        elif sub_mode == Mode.MIXED:
            if sub_mode_ch < PL:
                ch = MIXED_CHARS[sub_mode_ch]
            elif sub_mode_ch == PL:
                sub_mode = Mode.PUNCT
                latched_mode = sub_mode
            elif sub_mode_ch == 26:
                ch = " "
            elif sub_mode_ch == LL:
                sub_mode = Mode.LOWER
                latched_mode = sub_mode
            elif sub_mode_ch in (AL, TEXT_COMPACTION_MODE_LATCH):
                sub_mode = Mode.ALPHA
                latched_mode = sub_mode
            elif sub_mode_ch == PS:
                prior_to_shift_mode = sub_mode
                sub_mode = Mode.PUNCT_SHIFT
            elif sub_mode_ch == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
                ch = chr(byte_data[idx])
        elif sub_mode == Mode.PUNCT:
            if sub_mode_ch < PAL:
                ch = PUNCT_CHARS[sub_mode_ch]
            elif sub_mode_ch in (PAL, TEXT_COMPACTION_MODE_LATCH):
                sub_mode = Mode.ALPHA
                latched_mode = sub_mode
            elif sub_mode_ch == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
                ch = chr(byte_data[idx])
        elif sub_mode == Mode.ALPHA_SHIFT:
            sub_mode = prior_to_shift_mode
            if sub_mode_ch < 26:
                ch = chr(ord("A") + sub_mode_ch)
            elif sub_mode_ch == 26:
                ch = " "
            elif sub_mode_ch == TEXT_COMPACTION_MODE_LATCH:
                sub_mode = Mode.ALPHA
        elif sub_mode == Mode.PUNCT_SHIFT:
            sub_mode = prior_to_shift_mode
            if sub_mode_ch < PAL:
                ch = PUNCT_CHARS[sub_mode_ch]
            elif sub_mode_ch in (PAL, TEXT_COMPACTION_MODE_LATCH):
                sub_mode = Mode.ALPHA
            elif sub_mode_ch == MODE_SHIFT_TO_BYTE_COMPACTION_MODE:
                ch = chr(byte_data[idx])

        if ch:
            result.append(ch)
    return latched_mode


def _byte_compaction(
    mode: int,
    codewords: list[int],
    code_index: int,
    result: list[str],
    count: int,
) -> int:
    end = False
    while code_index < count and not end:
        if code_index >= count or codewords[code_index] >= TEXT_COMPACTION_MODE_LATCH:
            end = True
            continue

        value = 0
        chunk: list[int] = []
        while (
            code_index < count
            and len(chunk) < 5
            and codewords[code_index] < TEXT_COMPACTION_MODE_LATCH
        ):
            chunk.append(codewords[code_index])
            value = 900 * value + codewords[code_index]
            code_index += 1

        if len(chunk) == 5 and (
            mode == BYTE_COMPACTION_MODE_LATCH_6
            or (code_index < count and codewords[code_index] < TEXT_COMPACTION_MODE_LATCH)
        ):
            for i in range(6):
                result.append(chr((value >> (8 * (5 - i))) & 0xFF))
        else:
            for code in chunk:
                result.append(chr(code))

    return code_index


def _numeric_compaction(
    codewords: list[int],
    code_index: int,
    result: list[str],
    count: int,
) -> int:
    numeric_codewords: list[int] = []
    end = False
    while code_index < count and not end:
        code = codewords[code_index]
        code_index += 1
        if code < TEXT_COMPACTION_MODE_LATCH:
            numeric_codewords.append(code)
        else:
            code_index -= 1
            end = True

        if numeric_codewords and (
            len(numeric_codewords) % MAX_NUMERIC_CODEWORDS == 0 or end
        ):
            result.append(_decode_base900_to_base10(numeric_codewords))
            numeric_codewords = []

    return code_index


def _decode_base900_to_base10(codewords: list[int]) -> str:
    total = 0
    count = len(codewords)
    for idx, codeword in enumerate(codewords):
        total += EXP900[count - idx - 1] * codeword
    as_string = str(total)
    if not as_string or as_string[0] != "1":
        raise ValueError("Invalid numeric compaction payload.")
    return as_string[1:]
