"""Canonical shared OCR vocabulary definitions for Flinch Stage 2 (OCR) and Stage 3 (Layout)."""
from __future__ import annotations

import unicodedata

# Backward-compatible Stage 2 v7 vocab:
# Index 0 = CTC blank; 1..95 = printable ASCII 32..126; 96 = bullet/unknown.
OCR_V7_CHARS: str = "".join(chr(c) for c in range(32, 127)) + "•"
OCR_V7_NUM_CLASSES: int = len(OCR_V7_CHARS) + 1  # 97
OCR_V7_CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(OCR_V7_CHARS)}

# Stage 2 v8 multilingual vocab:
#   - Printable ASCII 32..126 (95 chars)
#   - Extended Latin diacritics for de, fr, es, pt, pl, tr (75 chars)
#   - Cyrillic for Russian (66 chars) and Kazakh (18 chars)
#   - Common currency & UI punctuation (10 chars)
# Total: 264 characters; index 0 = CTC blank -> 265 CTC classes.
_ASCII_PRINTABLE = "".join(chr(c) for c in range(32, 127))

_EXT_LATIN_RAW = (
    "ÄÖÜäöüß"                                  # de
    "ÀÂÆÇÈÉÊËÎÏÔŒÙÛÜŸàâæçèéêëîïôœùûüÿ"         # fr
    "ÁÉÍÑÓÚÜáéíñóúü¿¡"                         # es
    "ÀÁÂÃÇÉÊÍÓÔÕÚàáâãçéêíóôõú"                 # pt
    "ĄĆĘŁŃÓŚŹŻąćęłńóśźż"                       # pl
    "ÇĞİÖŞÜçğıöşü"                             # tr
)
EXT_LATIN_CHARS: str = "".join(sorted(set(_EXT_LATIN_RAW)))

CYRILLIC_RU_CHARS: str = (
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
)
CYRILLIC_KK_CHARS: str = "ӘҒҚҢӨҰҮҺІәғқңөұүһі"
CURRENCY_PUNCT_CHARS: str = "•€£₽₸—–«»№"

OCR_V8_CHARS: str = (
    _ASCII_PRINTABLE
    + EXT_LATIN_CHARS
    + CYRILLIC_RU_CHARS
    + CYRILLIC_KK_CHARS
    + CURRENCY_PUNCT_CHARS
)
OCR_V8_NUM_CLASSES: int = len(OCR_V8_CHARS) + 1  # 265
OCR_V8_CHAR_TO_IDX: dict[str, int] = {ch: i + 1 for i, ch in enumerate(OCR_V8_CHARS)}
OCR_V8_UNK_IDX: int = OCR_V8_CHAR_TO_IDX["•"]

assert len(OCR_V8_CHARS) == len(set(OCR_V8_CHARS)), "Duplicate characters in OCR_V8_CHARS"
assert OCR_V8_CHARS[:95] == _ASCII_PRINTABLE, "ASCII-95 must stay at indices 1..95 for v7 head transfer"

# Special non-decomposing Extended Latin and punctuation folds for ASCII-97 layout_v11b compatibility.
_V11B_SPECIAL_MAP: dict[str, str] = {
    "ß": "ss",
    "Æ": "AE",
    "æ": "ae",
    "Œ": "OE",
    "œ": "oe",
    "Ł": "L",
    "ł": "l",
    "ı": "i",
    "İ": "I",
    "—": "-",
    "–": "-",
    "«": '"',
    "»": '"',
    "№": "#",
    "¿": "?",
    "¡": "!",
}
_CYRILLIC_SET = frozenset(CYRILLIC_RU_CHARS + CYRILLIC_KK_CHARS)


# Stage 3 v12 native multilingual vocab (1:1 aligned with OCR_V8_CHARS):
#   0      = padding (padding_idx=0)
#   1..264 = OCR_V8_CHARS[0..263] (1..95 ASCII, 96..170 Ext Latin, 171..236 RU, 237..254 KK, 255..264 Currency/Punct)
#   265    = <UNK> (for CJK, Arabic, Hangul, emoji, or any char outside OCR_V8_CHARS)
LAYOUT_V12_VOCAB_SIZE: int = len(OCR_V8_CHARS) + 2  # 266
LAYOUT_V12_UNK_IDX: int = len(OCR_V8_CHARS) + 1     # 265


def encode_for_layout_v12(text: str, max_len: int = 128) -> list[int]:
    """Encode NFC-normalized text directly into layout_v12 token IDs (0=pad, 1..264=OCR_V8_CHARS, 265=<UNK>)."""
    norm = unicodedata.normalize("NFC", text)
    ids = [OCR_V8_CHAR_TO_IDX.get(c, LAYOUT_V12_UNK_IDX) for c in norm[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def encode_ocr_v8_target(text: str) -> list[int]:
    """Encode NFC-normalized Unicode text into OCR_V8 CTC target indices (1..264)."""
    norm = unicodedata.normalize("NFC", text)
    return [OCR_V8_CHAR_TO_IDX.get(c, OCR_V8_UNK_IDX) for c in norm]


def ctc_greedy_decode_vocab(logits, charset: str) -> list[str]:
    """Greedy CTC collapse using the supplied charset (index 0 = blank)."""
    preds = logits.argmax(axis=-1)
    max_idx = len(charset)
    out: list[str] = []
    for seq in preds:
        chars: list[str] = []
        prev = 0
        for idx in seq:
            idx_int = int(idx)
            if 0 < idx_int <= max_idx and idx_int != prev:
                chars.append(charset[idx_int - 1])
            prev = idx_int
        out.append("".join(chars))
    return out


def fold_for_layout_v11b(text: str) -> str:
    """Fold Extended Latin diacritics to ASCII via NFKD; map Cyrillic/unknowns to chr(127) (<UNK>)."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        cp = ord(ch)
        if 32 <= cp <= 126:
            out.append(ch)
        elif ch in _V11B_SPECIAL_MAP:
            out.append(_V11B_SPECIAL_MAP[ch])
        elif ch in _CYRILLIC_SET or (0x0400 <= cp <= 0x052F):
            out.append("\x7f")
        else:
            decomp = unicodedata.normalize("NFKD", ch)
            ascii_base = "".join(c for c in decomp if 32 <= ord(c) <= 126)
            out.append(ascii_base if ascii_base else "\x7f")
    return "".join(out)
