"""Phase C: Mathematical keystreams (primes, totient phi(p), gaps, Fibonacci, Lucas, LCG) + cross-page self-key."""

from __future__ import annotations

from typing import Sequence

from gematria import (
    IDX_TO_LATIN,
    MOD,
    apply_shift_stream,
    first_n_primes,
    indices_to_latin,
)
from score.scorer import GPScorer


def _fibonacci(n: int, a: int = 0, b: int = 1) -> list[int]:
    out = []
    for _ in range(n):
        out.append(a % MOD)
        a, b = b, (a + b) % MOD
    return out


def _collatz_steps(n: int) -> list[int]:
    out = []
    for x in range(1, n + 1):
        steps = 0
        v = x
        while v != 1:
            v = v // 2 if v % 2 == 0 else 3 * v + 1
            steps += 1
        out.append(steps % MOD)
    return out


def run_phase_c(
    idxs: Sequence[int],
    scorer: GPScorer,
    solved_key_streams: dict[str, list[int]] | None = None,
    top_k: int = 15,
) -> tuple[int, list[dict]]:
    """Test mathematical sequences and solved LP pages as running keys (with skip-rune variants)."""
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
                        "phase": "C",
                        "label": label,
                        "bi_score": round(score, 5),
                        "uni_score": round(scorer.score_unigram(out), 5),
                        "preview": indices_to_latin(out[:90]),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    primes = first_n_primes(n + 500)
    streams: dict[str, list[int]] = {
        "primes": [p % MOD for p in primes],
        "totient_primes": [(p - 1) % MOD for p in primes],
        "prime_plus1": [(p + 1) % MOD for p in primes],
        "prime_gaps": [(primes[i + 1] - primes[i]) % MOD for i in range(len(primes) - 1)],
        "prime_sq": [(p * p) % MOD for p in primes],
        "fib_0_1": _fibonacci(n + 500, 0, 1),
        "lucas_2_1": _fibonacci(n + 500, 2, 1),
        "squares": [(i * i) % MOD for i in range(n + 500)],
        "cubes": [(i * i * i) % MOD for i in range(n + 500)],
        "triangular": [((i * (i + 1)) // 2) % MOD for i in range(n + 500)],
        "collatz_len": _collatz_steps(n + 200),
    }

    modes = ("sub", "add", "atbash_sub", "beaufort")
    # Test mathematical streams with offsets 0..200 (step 1 for 0..30, step 5 for rest) + none & F-skip
    offsets = list(range(30)) + list(range(30, 201, 5))
    skip_opts: list[tuple[str, frozenset[int], str]] = [
        ("none", frozenset(), "preserve_and_hold"),
        ("skip_F", frozenset({0}), "preserve_and_hold"),
        ("skip_F_pt", frozenset({0}), "skip_on_plaintext"),
        ("skip_F_hold", frozenset({0}), "shift_and_hold"),
    ]

    for sname, svals in streams.items():
        for mode in modes:
            for skname, skset, skpol in skip_opts:
                for off in offsets:
                    out = apply_shift_stream(
                        arr, svals, mode=mode, skip_runes=skset, skip_policy=skpol, key_offset=off
                    )
                    n_tests += 1
                    _record(scorer.score_bigram(out), f"{sname}:{mode}:{skname}:off={off}", out)

    # Test ALL 29 single-rune skips for primes & totient_primes at offsets 0..3
    for sname in ("primes", "totient_primes", "prime_gaps"):
        svals = streams[sname]
        for r in range(MOD):
            for mode in ("sub", "add"):
                for off in range(3):
                    out = apply_shift_stream(
                        arr, svals, mode=mode, skip_runes=frozenset({r}), key_offset=off
                    )
                    n_tests += 1
                    _record(
                        scorer.score_bigram(out),
                        f"{sname}:{mode}:skip_{IDX_TO_LATIN[r]}:off={off}",
                        out,
                    )

    # Cross-page self-keys (e.g., solved LP1 / LP2/56 / LP2/57 plaintext & reversed)
    if solved_key_streams:
        for kname, kvals in solved_key_streams.items():
            if len(kvals) < 10:
                continue
            for direction, seq in (("fwd", kvals), ("rev", list(reversed(kvals)))):
                for mode in modes:
                    for skname, skset, skpol in skip_opts[:3]:
                        max_off = min(len(seq), 250)
                        for off in range(max_off):
                            out = apply_shift_stream(
                                arr, seq, mode=mode, skip_runes=skset, skip_policy=skpol, key_offset=off
                            )
                            n_tests += 1
                            _record(
                                scorer.score_bigram(out),
                                f"selfkey:{kname}:{direction}:{mode}:{skname}:off={off}",
                                out,
                            )

    results = [info for _, info in sorted(best, key=lambda x: -x[0])]
    return n_tests, results
