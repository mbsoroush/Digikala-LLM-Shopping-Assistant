"""Persian text normalization and tokenization for lexical retrieval."""

from __future__ import annotations

import re

_CHAR_MAP = {
    0x064A: "\u06cc",  # Arabic yeh -> Persian yeh
    0x0649: "\u06cc",  # alef maksura -> Persian yeh
    0x0643: "\u06a9",  # Arabic kaf -> Persian kaf
    0x200C: " ",  # zero-width non-joiner -> space
    0x200D: " ",
    0x200E: " ",
    0x200F: " ",
    0x00A0: " ",
}
_CHAR_MAP.update({0x0660 + i: str(i) for i in range(10)})  # Arabic-Indic digits
_CHAR_MAP.update({0x06F0 + i: str(i) for i in range(10)})  # Persian digits
_TABLE = str.maketrans(_CHAR_MAP)
_DIACRITICS = re.compile("[\u064b-\u0652\u0640]")
_WORD = re.compile(r"\w+")


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text.translate(_TABLE).lower())
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return _WORD.findall(normalize(text))
