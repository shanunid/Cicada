"""Canonical Gematria Primus (29-rune mod 29) utilities for Liber Primus analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

# (index, rune_char, prime, latin_canonical)
GEMATRIA_TABLE: tuple[tuple[int, str, int, str], ...] = (
    (0, "ᚠ", 2, "F"),
    (1, "ᚢ", 3, "U"),
    (2, "ᚦ", 5, "TH"),
    (3, "ᚩ", 7, "O"),
    (4, "ᚱ", 11, "R"),
    (5, "ᚳ", 13, "C"),
    (6, "ᚷ", 17, "G"),
    (7, "ᚹ", 19, "W"),
    (8, "ᚻ", 23, "H"),
    (9, "ᚾ", 29, "N"),
    (10, "ᛁ", 31, "I"),
    (11, "ᛄ", 37, "J"),
    (12, "ᛇ", 41, "EO"),
    (13, "ᛈ", 43, "P"),
    (14, "ᛉ", 47, "X"),
    (15, "ᛋ", 53, "S"),
    (16, "ᛏ", 59, "T"),
    (17, "ᛒ", 61, "B"),
    (18, "ᛖ", 67, "E"),
    (19, "ᛗ", 71, "M"),
    (20, "ᛚ", 73, "L"),
    (21, "ᛝ", 79, "ING"),
    (22, "ᛟ", 83, "OE"),
    (23, "ᛞ", 89, "D"),
    (24, "ᚪ", 97, "A"),
    (25, "ᚫ", 101, "AE"),
    (26, "ᚣ", 103, "Y"),
    (27, "ᛡ", 107, "IO"),
    (28, "ᛠ", 109, "EA"),
)

MOD = 29

RUNE_TO_IDX: dict[str, int] = {r: i for i, r, _, _ in GEMATRIA_TABLE}
# Observed alternate Unicode glyph in scream314/pages_and_ciphers.md (LP2/56.jpg: U+16C2 'ᛂ' == 'ᚾ' N)
RUNE_ALT_TO_IDX: dict[str, int] = {**RUNE_TO_IDX, "\u16c2": 9}
IDX_TO_RUNE: tuple[str, ...] = tuple(r for _, r, _, _ in GEMATRIA_TABLE)
IDX_TO_PRIME: tuple[int, ...] = tuple(p for _, _, p, _ in GEMATRIA_TABLE)
IDX_TO_LATIN: tuple[str, ...] = tuple(l for _, _, _, l in GEMATRIA_TABLE)
RUNE_SET: frozenset[str] = frozenset(RUNE_ALT_TO_IDX.keys())

# Alternate spellings accepted by Cicada Gematria Primus
LATIN_MULTI_MAP: tuple[tuple[str, int], ...] = (
    ("ING", 21),
    ("NG", 21),
    ("TH", 2),
    ("EO", 12),
    ("OE", 22),
    ("AE", 25),
    ("IO", 27),
    ("IA", 27),
    ("EA", 28),
)

LATIN_SINGLE_MAP: dict[str, int] = {
    "F": 0,
    "U": 1,
    "V": 1,
    "O": 3,
    "R": 4,
    "C": 5,
    "K": 5,
    "Q": 5,
    "G": 6,
    "W": 7,
    "H": 8,
    "N": 9,
    "I": 10,
    "J": 11,
    "P": 13,
    "X": 14,
    "S": 15,
    "Z": 15,
    "T": 16,
    "B": 17,
    "E": 18,
    "M": 19,
    "L": 20,
    "D": 23,
    "A": 24,
    "Y": 26,
}

# Standard word/clause delimiters used across transcriptions
WORD_SEPS = frozenset({"-", "•", "·", " "})
CLAUSE_SEPS = frozenset({".", "⊹", "⁖", "᛭", "!", "?", ";", ":"})


def is_rune(ch: str) -> bool:
    return ch in RUNE_SET


def runes_to_indices(text: str) -> list[int]:
    return [RUNE_ALT_TO_IDX[ch] for ch in text if ch in RUNE_ALT_TO_IDX]


def indices_to_runes(idxs: Iterable[int]) -> str:
    return "".join(IDX_TO_RUNE[i % MOD] for i in idxs)


def indices_to_latin(idxs: Iterable[int]) -> str:
    return "".join(IDX_TO_LATIN[i % MOD] for i in idxs)


def latin_to_indices(text: str) -> list[int]:
    """Greedy conversion from English/Latin text to Gematria Primus indices."""
    s = text.upper()
    out: list[int] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if not ("A" <= ch <= "Z"):
            i += 1
            continue
        matched = False
        for token, idx in LATIN_MULTI_MAP:
            if s.startswith(token, i):
                out.append(idx)
                i += len(token)
                matched = True
                break
        if matched:
            continue
        if ch in LATIN_SINGLE_MAP:
            out.append(LATIN_SINGLE_MAP[ch])
        i += 1
    return out


def latin_to_runes(text: str) -> str:
    return indices_to_runes(latin_to_indices(text))


def latin_words_to_indices(text: str) -> list[list[int]]:
    """Split text into alphabetic words and convert each to GP indices."""
    words: list[list[int]] = []
    cur: list[str] = []
    for ch in text:
        if "A" <= ch <= "Z" or "a" <= ch <= "z":
            cur.append(ch)
        elif cur:
            idxs = latin_to_indices("".join(cur))
            if idxs:
                words.append(idxs)
            cur = []
    if cur:
        idxs = latin_to_indices("".join(cur))
        if idxs:
            words.append(idxs)
    return words


def atbash(idxs: Sequence[int]) -> list[int]:
    return [(28 - x) % MOD for x in idxs]


def apply_shift_stream(
    idxs: Sequence[int],
    shifts: Sequence[int],
    mode: str = "sub",
    skip_runes: frozenset[int] = frozenset(),
    skip_policy: str = "preserve_and_hold",
    key_offset: int = 0,
    key_stride: int = 1,
) -> list[int]:
    """Apply a modular-29 shift stream with generalized skip-rune handling.

    Modes:
      - "sub": (c - k) % 29
      - "add": (c + k) % 29
      - "atbash_sub": ((28 - c) - k) % 29
      - "atbash_add": ((28 - c) + k) % 29
      - "beaufort": (k - c) % 29
      - "neg_add": (-c - k) % 29

    skip_policy:
      - "preserve_and_hold": if c in skip_runes, emit c unchanged, don't advance key
      - "preserve_and_advance": if c in skip_runes, emit c unchanged, advance key
      - "shift_and_hold": apply shift, don't advance key if c in skip_runes
      - "skip_on_plaintext": compute p; if p in skip_runes, emit c unchanged & hold key
    """
    if not shifts:
        raise ValueError("shifts cannot be empty")
    m = len(shifts)
    kpos = key_offset
    out: list[int] = []

    def _transform(c: int, k: int) -> int:
        if mode == "sub":
            return (c - k) % MOD
        if mode == "add":
            return (c + k) % MOD
        if mode == "atbash_sub":
            return (28 - c - k) % MOD
        if mode == "atbash_add":
            return (28 - c + k) % MOD
        if mode == "beaufort":
            return (k - c) % MOD
        if mode == "neg_add":
            return (-c - k) % MOD
        raise ValueError(f"Unknown mode: {mode}")

    for c in idxs:
        if skip_runes and skip_policy == "preserve_and_hold" and c in skip_runes:
            out.append(c)
            continue
        if skip_runes and skip_policy == "preserve_and_advance" and c in skip_runes:
            out.append(c)
            kpos += key_stride
            continue

        k = shifts[kpos % m]
        p = _transform(c, k)

        if skip_runes and skip_policy == "skip_on_plaintext" and p in skip_runes:
            out.append(c)
            continue
        out.append(p)
        if skip_runes and skip_policy == "shift_and_hold" and c in skip_runes:
            continue
        kpos += key_stride
    return out


def first_n_primes(n: int) -> list[int]:
    """Generate the first n prime numbers."""
    if n <= 0:
        return []
    # Upper bound estimate for nth prime
    if n < 6:
        limit = 15
    else:
        import math

        limit = int(n * (math.log(n) + math.log(math.log(n)) + 2)) + 10
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * (((limit - i * i) // i) + 1)
    primes = [i for i, is_p in enumerate(sieve) if is_p]
    return primes[:n]


def totient_primes(n: int) -> list[int]:
    return [p - 1 for p in first_n_primes(n)]


@dataclass
class TokenStream:
    """Preserves both rune indices and word boundaries for exact analysis."""

    raw: str
    words: list[list[int]]
    indices: list[int]
    word_boundaries: list[int]  # rune index where each word starts
    clause_boundaries: list[int]  # rune index where each clause starts
    line_boundaries: list[int]  # rune index where each line starts


def tokenize_runes(text: str) -> TokenStream:
    """Extract rune indices plus word/clause/line boundaries from raw runic text."""
    words: list[list[int]] = []
    indices: list[int] = []
    word_boundaries: list[int] = []
    clause_boundaries: list[int] = []
    line_boundaries: list[int] = []

    cur_word: list[int] = []
    at_word_start = True
    at_clause_start = True
    at_line_start = True

    for ch in text:
        if ch in RUNE_ALT_TO_IDX:
            pos = len(indices)
            if at_word_start:
                word_boundaries.append(pos)
                at_word_start = False
            if at_clause_start:
                clause_boundaries.append(pos)
                at_clause_start = False
            if at_line_start:
                line_boundaries.append(pos)
                at_line_start = False
            idx = RUNE_ALT_TO_IDX[ch]
            indices.append(idx)
            cur_word.append(idx)
        elif ch == "\n":
            if cur_word:
                words.append(cur_word)
                cur_word = []
            at_word_start = True
            at_line_start = True
        elif ch in CLAUSE_SEPS:
            if cur_word:
                words.append(cur_word)
                cur_word = []
            at_word_start = True
            at_clause_start = True
        elif ch in WORD_SEPS or ch.isspace():
            if cur_word:
                words.append(cur_word)
                cur_word = []
            at_word_start = True
        # ignore decorative/unknown symbols without breaking words unless separator

    if cur_word:
        words.append(cur_word)

    return TokenStream(
        raw=text,
        words=words,
        indices=indices,
        word_boundaries=word_boundaries,
        clause_boundaries=clause_boundaries,
        line_boundaries=line_boundaries,
    )
