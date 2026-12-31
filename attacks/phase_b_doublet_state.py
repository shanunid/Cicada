"""Phase B: Doublet-suppression & state-machine / affine / differential / transposition tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gematria import MOD, apply_shift_stream, indices_to_latin
from score.scorer import GPScorer, doublet_rate, index_of_coincidence


def run_phase_b(
    idxs: Sequence[int],
    scorer: GPScorer,
    top_k: int = 15,
) -> tuple[int, list[dict]]:
    """Test affine, differential mod 29, multiplicative, and simple transpositions."""
    arr = list(idxs)
    n = len(arr)
    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _record(score: float, label: str, out: list[int]) -> None:
        nonlocal best
        if len(best) < top_k or score > best[0][0]:
            best.append(
                (
                    score,
                    {
                        "phase": "B",
                        "label": label,
                        "bi_score": round(score, 5),
                        "uni_score": round(scorer.score_unigram(out), 5),
                        "ioc": round(index_of_coincidence(out), 5),
                        "dbl": round(doublet_rate(out), 5),
                        "preview": indices_to_latin(out[:90]),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    # 1. Affine cipher p = (a*c + b) mod 29 for all gcd(a,29)=1 (a=1..28, b=0..28)
    for a in range(1, MOD):
        for b in range(MOD):
            out = [(a * c + b) % MOD for c in arr]
            n_tests += 1
            _record(scorer.score_bigram(out), f"affine:a={a},b={b}", out)

    # 2. Differential stream D[i] = (C[i] - C[i-1]) mod 29 with Caesar shift
    if n >= 3:
        diff1 = [(arr[i] - arr[i - 1]) % MOD for i in range(1, n)]
        for s in range(MOD):
            out = [(d + s) % MOD for d in diff1]
            n_tests += 1
            _record(scorer.score_bigram(out), f"diff1:s={s}", out)
        # Reversed differential
        diff1_rev = [(arr[i - 1] - arr[i]) % MOD for i in range(1, n)]
        for s in range(MOD):
            out = [(d + s) % MOD for d in diff1_rev]
            n_tests += 1
            _record(scorer.score_bigram(out), f"diff1_rev:s={s}", out)

    # 3. Skip-on-repeat / Enigma-like cumulative shift:
    #    test whether reading every stride k (2..30) yields higher IoC/bigram (columnar)
    for stride in range(2, 31):
        cols = [arr[c::stride] for c in range(stride)]
        flat = [x for col in cols for x in col]
        for mode in ("sub", "atbash_sub"):
            for s in range(MOD):
                out = apply_shift_stream(flat, [s], mode=mode)
                n_tests += 1
                _record(scorer.score_bigram(out), f"columnar:w={stride}:{mode}:s={s}", out)

    # 4. Reverse whole page & rail-fence (rails 2..6) + Caesar
    rev = list(reversed(arr))
    for s in range(MOD):
        out = [(c - s) % MOD for c in rev]
        n_tests += 1
        _record(scorer.score_bigram(out), f"reversed:s={s}", out)

    # 5. State-dependent shift: shift advances by +1 when rune is in a boundary or F, etc.
    #    Also test "running diff of plaintext": p[i] = (c[i] - sum_{j<i} c[j]) mod 29
    running_sum = []
    acc = 0
    for c in arr:
        running_sum.append((c - acc) % MOD)
        acc = (acc + c) % MOD
    for s in range(MOD):
        out = [(x - s) % MOD for x in running_sum]
        n_tests += 1
        _record(scorer.score_bigram(out), f"cum_ct_sub:s={s}", out)

    results = [info for _, info in sorted(best, key=lambda x: -x[0])]
    return n_tests, results
