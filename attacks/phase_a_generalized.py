"""Phase A: Generalized Cicada known-mechanism sweeps (Atbash/Vigenere/Beaufort/Autokey + all 29 skip-runes)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gematria import (
    IDX_TO_LATIN,
    MOD,
    apply_shift_stream,
    indices_to_latin,
    latin_to_indices,
)
from score.scorer import GPScorer

# High-value Cicada-themed candidate keywords (extending known DIVINITY / FIRFUMFERENFE)
CICADA_KEYWORDS: list[str] = [
    "DIVINITY",
    "FIRFUMFERENFE",
    "WELCOME",
    "INSTAR",
    "EMERGENCE",
    "CIRCUMFERENCE",
    "CIRCUMFERENCES",
    "PILGRIM",
    "WISDOM",
    "KNOWLEDGE",
    "TRUTH",
    "ENLIGHTENMENT",
    "PRIMUS",
    "LIBER",
    "LIBERPRIMUS",
    "LIBERSECUNDUS",
    "INTUS",
    "PARABLE",
    "CONSUMPTION",
    "PRESERVATION",
    "ADHERENCE",
    "OBEDIENCE",
    "SILENCE",
    "STILLNESS",
    "DEATH",
    "REBIRTH",
    "AWAKENING",
    "ILLUSION",
    "REALITY",
    "COMMAND",
    "WARNING",
    "INSTRUCTION",
    "SACRED",
    "KOAN",
    "AGRIPPA",
    "MABINOGION",
    "TALIESIN",
    "BLAKE",
    "EMERSON",
    "CROWLEY",
    "CICADA",
    "SURFACE",
    "TUNNEL",
    "SHADOW",
    "LIGHT",
    "DARKNESS",
    "SHED",
    "VOID",
    "UNITY",
    "INFINITY",
    "GOD",
    "SELF",
    "MIND",
    "SPIRIT",
    "SOUL",
    "REASON",
    "LOGIC",
    "MEANING",
    "EXPERIENCE",
    "THELEMA",
    "WILL",
    "LOVE",
    "LAW",
    "ONE",
    "ALL",
    "NOTHING",
    "EVERYTHING",
    "BELIEVE",
    "QUESTION",
    "SEEK",
    "FIND",
    "PATH",
    "JOURNEY",
    "SECRET",
    "KEY",
    "CIPHER",
    "GEMATRIA",
    "PRIME",
    "PRIMES",
    "TOTIENT",
    "EULER",
    "FIBONACCI",
    "LUCAS",
    "SHANNON",
    "TURING",
    "GOEDEL",
    "BACH",
    "ESCHER",
]


def run_phase_a(
    idxs: Sequence[int],
    word_boundaries: Sequence[int],
    scorer: GPScorer,
    top_k: int = 15,
) -> tuple[int, list[dict]]:
    """Run generalized Caesar, Vigenere/Beaufort/Atbash + skip-rune, autokey, and progressive shifts."""
    arr = list(idxs)
    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _record(score: float, label: str, out: list[int], extra: dict | None = None) -> None:
        nonlocal best
        if len(best) < top_k or score > best[0][0]:
            info = {
                "phase": "A",
                "label": label,
                "bi_score": round(score, 5),
                "uni_score": round(scorer.score_unigram(out), 5),
                "preview": indices_to_latin(out[:90]),
            }
            if extra:
                info.update(extra)
            best.append((score, info))
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    modes = ("sub", "add", "atbash_sub", "beaufort")
    # 1. All single shifts (Caesar / Atbash / Beaufort)
    for mode in modes:
        for s in range(MOD):
            out = apply_shift_stream(arr, [s], mode=mode)
            n_tests += 1
            _record(scorer.score_bigram(out), f"caesar:{mode}:s={s}", out)

    # 2. Progressive linear shifts k[i] = (a*i + b) % 29
    for mode in ("sub", "add", "atbash_sub"):
        for a in range(1, MOD):
            for b in range(MOD):
                shifts = [(a * i + b) % MOD for i in range(len(arr))]
                out = apply_shift_stream(arr, shifts, mode=mode)
                n_tests += 1
                _record(scorer.score_bigram(out), f"linear:{mode}:a={a},b={b}", out)

    # 3. Cicada keywords across modes + NO skip + ALL 29 single-rune skips (preserve_and_hold)
    skip_candidates: list[tuple[str, frozenset[int], str]] = [
        ("none", frozenset(), "preserve_and_hold"),
    ]
    for r in range(MOD):
        skip_candidates.append((f"skip_{IDX_TO_LATIN[r]}", frozenset({r}), "preserve_and_hold"))
    # Known Cicada F-skip alternate policies
    skip_candidates.append(("skip_F_pt", frozenset({0}), "skip_on_plaintext"))
    skip_candidates.append(("skip_F_adv", frozenset({0}), "preserve_and_advance"))
    skip_candidates.append(("skip_F_hold", frozenset({0}), "shift_and_hold"))

    for kw in CICADA_KEYWORDS:
        k_idxs = latin_to_indices(kw)
        if not k_idxs:
            continue
        for mode in modes:
            # First test no-skip and F-skip across all offsets 0..len(k)-1
            for skip_name, skip_set, policy in skip_candidates:
                offsets = range(len(k_idxs)) if skip_name in ("none", "skip_F") else (0,)
                for off in offsets:
                    out = apply_shift_stream(
                        arr,
                        k_idxs,
                        mode=mode,
                        skip_runes=skip_set,
                        skip_policy=policy,
                        key_offset=off,
                    )
                    n_tests += 1
                    _record(
                        scorer.score_bigram(out),
                        f"kw:{kw}:{mode}:{skip_name}:off={off}",
                        out,
                    )

    # 4. Autokey (ciphertext-feedback and plaintext-feedback) with all 29 single-rune primers
    for primer in range(MOD):
        for sign in (-1, 1):
            # CT autokey: p[i] = (c[i] + sign * c[i-1]) % 29
            out_ct = [(arr[0] + sign * primer) % MOD]
            for i in range(1, len(arr)):
                out_ct.append((arr[i] + sign * arr[i - 1]) % MOD)
            n_tests += 1
            _record(scorer.score_bigram(out_ct), f"autokey_ct:sign={sign}:p={primer}", out_ct)

            # PT autokey: p[i] = (c[i] + sign * p[i-1]) % 29
            out_pt = [(arr[0] + sign * primer) % MOD]
            for i in range(1, len(arr)):
                out_pt.append((arr[i] + sign * out_pt[i - 1]) % MOD)
            n_tests += 1
            _record(scorer.score_bigram(out_pt), f"autokey_pt:sign={sign}:p={primer}", out_pt)

            # PT autokey with F-skip
            out_ptf = []
            prev = primer
            for c in arr:
                if c == 0:
                    out_ptf.append(0)
                    continue
                p = (c + sign * prev) % MOD
                out_ptf.append(p)
                prev = p
            n_tests += 1
            _record(scorer.score_bigram(out_ptf), f"autokey_pt_fskip:sign={sign}:p={primer}", out_ptf)

    # Sort descending by bigram score and enrich top candidates with full eval
    results = [info for _, info in sorted(best, key=lambda x: -x[0])]
    return n_tests, results
