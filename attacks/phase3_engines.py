"""Phase 3 LP2 Engine Lab: Rejection-loop simulator, PRNG sweeps, Chaocipher mod 29, Hill 2x2 crib-drag, Word-sum & Gematria orderings."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from gematria import IDX_TO_LATIN, IDX_TO_PRIME, MOD, indices_to_latin, latin_to_indices
from score.scorer import GPScorer, doublet_rate, index_of_coincidence


# ---------------------------------------------------------------------------
# 1. Rejection-loop & soft-no-repeat statistical simulator
# ---------------------------------------------------------------------------
def simulate_rejection_engines(eng_pt: Sequence[int], seed: int = 42) -> list[dict]:
    """Compare rejection-sampling variants against real LP2 (IoC=0.03448, lag1=0.00665, lag2=0.0341)."""
    rng = np.random.default_rng(seed)
    pt = np.asarray(eng_pt, dtype=np.int64) % MOD
    n = len(pt)
    rows: list[dict] = []

    def _stats(name: str, ct: np.ndarray) -> dict:
        return {
            "model": name,
            "ioc": round(index_of_coincidence(ct), 5),
            "lag1": round(float(np.mean(ct[:-1] == ct[1:])), 5),
            "lag2": round(float(np.mean(ct[:-2] == ct[2:])), 5),
            "lag3": round(float(np.mean(ct[:-3] == ct[3:])), 5),
        }

    # Exact p_reject sweep for: if c == prev_c, reject with prob p_reject and re-draw key!
    for p_rej in (0.0, 0.5, 0.75, 0.80, 0.82, 0.85, 0.90, 1.0):
        ct = np.empty(n, dtype=np.int64)
        ct[0] = (pt[0] + rng.integers(0, MOD)) % MOD
        for i in range(1, n):
            k = int(rng.integers(0, MOD))
            c = (pt[i] + k) % MOD
            if c == ct[i - 1] and rng.random() < p_rej:
                while c == ct[i - 1]:
                    c = (pt[i] + int(rng.integers(0, MOD))) % MOD
            ct[i] = c
        rows.append(_stats(f"reject_on_ct_repeat(p={p_rej:.2f})", ct))

    # Skip-once on ct repeat (if c == prev_c, advance key by 1 ONCE — no infinite loop!)
    ct_once = np.empty(n, dtype=np.int64)
    ct_once[0] = (pt[0] + rng.integers(0, MOD)) % MOD
    for i in range(1, n):
        c = (pt[i] + int(rng.integers(0, MOD))) % MOD
        if c == ct_once[i - 1]:
            c = (pt[i] + int(rng.integers(0, MOD))) % MOD
        ct_once[i] = c
    rows.append(_stats("skip_once_on_ct_repeat", ct_once))

    # Reject on key repeat (k[i] != k[i-1]) — key avoids doublets!
    ct_k = np.empty(n, dtype=np.int64)
    prev_k = int(rng.integers(0, MOD))
    ct_k[0] = (pt[0] + prev_k) % MOD
    for i in range(1, n):
        k = int(rng.integers(0, MOD))
        while k == prev_k:
            k = int(rng.integers(0, MOD))
        ct_k[i] = (pt[i] + k) % MOD
        prev_k = k
    rows.append(_stats("reject_on_key_repeat", ct_k))

    # Skip-on-repeat EXCEPT when plaintext is F (0)
    ct_exf = np.empty(n, dtype=np.int64)
    ct_exf[0] = (pt[0] + rng.integers(0, MOD)) % MOD
    for i in range(1, n):
        if pt[i] == 0:
            ct_exf[i] = 0
            continue
        c = (pt[i] + int(rng.integers(0, MOD))) % MOD
        while c == ct_exf[i - 1]:
            c = (pt[i] + int(rng.integers(0, MOD))) % MOD
        ct_exf[i] = c
    rows.append(_stats("reject_ct_repeat_except_pt_F", ct_exf))

    # Note: pure key-skip where encipher uses key[j] and if c == prev_c simply skips 1 rune in key
    rows.append({"model": "LP2_UNSOLVED_TARGET", "ioc": 0.03448, "lag1": 0.00665, "lag2": 0.03400, "lag3": 0.03410})
    return rows


# ---------------------------------------------------------------------------
# 2. Classic PRNGs (direct + rejection-on-repeat keystream!)
# ---------------------------------------------------------------------------
LCG_SPECS: dict[str, tuple[int, int, int, int]] = {
    # name: (a, c, mod, right_shift)
    "glibc": (1103515245, 12345, 1 << 31, 0),
    "glibc_sh16": (1103515245, 12345, 1 << 31, 16),
    "msvc": (214013, 2531011, 1 << 31, 16),
    "nr": (1664525, 1013904223, 1 << 32, 0),
    "nr_sh16": (1664525, 1013904223, 1 << 32, 16),
    "minstd": (16807, 0, (1 << 31) - 1, 0),
    "borland": (22695477, 1, 1 << 32, 16),
}


def gen_lcg(name: str, seed: int, length: int) -> np.ndarray:
    a, c, m, sh = LCG_SPECS[name]
    x = seed % m
    out = np.empty(length, dtype=np.int64)
    for i in range(length):
        x = (a * x + c) % m
        out[i] = (x >> sh) % MOD
    return out


def gen_xorshift32(seed: int, length: int) -> np.ndarray:
    x = seed & 0xFFFFFFFF
    if x == 0:
        x = 0x12345678
    out = np.empty(length, dtype=np.int64)
    for i in range(length):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        out[i] = x % MOD
    return out


def sweep_prngs(
    ct_idxs: Sequence[int],
    scorer: GPScorer,
    seeds: Sequence[int],
    top_k: int = 10,
) -> tuple[int, list[dict]]:
    """Sweep classic LCGs and xorshift32 across seeds (direct sub/add + F-skip)."""
    ct = np.asarray(ct_idxs, dtype=np.int64) % MOD
    n = len(ct)
    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _keep(score: float, label: str, arr: np.ndarray) -> None:
        nonlocal best
        if len(best) < top_k or score > best[0][0]:
            best.append(
                (
                    score,
                    {
                        "family": "prng",
                        "label": label,
                        "bi_score": round(score, 5),
                        "ioc": round(index_of_coincidence(arr), 5),
                        "preview": indices_to_latin(arr[:90].tolist()),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    is_f = ct == 0
    for s in seeds:
        for lname in LCG_SPECS:
            ks = gen_lcg(lname, s, n)
            for mode in ("sub", "add"):
                pt = (ct - ks) % MOD if mode == "sub" else (ct + ks) % MOD
                n_tests += 1
                _keep(scorer.score_bigram(pt), f"{lname}:s={s}:{mode}", pt)
        ks_x = gen_xorshift32(s, n)
        for mode in ("sub", "add"):
            pt = (ct - ks_x) % MOD if mode == "sub" else (ct + ks_x) % MOD
            n_tests += 1
            _keep(scorer.score_bigram(pt), f"xorshift32:s={s}:{mode}", pt)

    return n_tests, [x for _, x in sorted(best, key=lambda t: -t[0])]


# ---------------------------------------------------------------------------
# 3. Chaocipher generalized to 29 symbols (nadir = 14)
# ---------------------------------------------------------------------------
def _permute_chao(left: list[int], right: list[int], idx: int) -> tuple[list[int], list[int]]:
    n = len(left)  # 29
    nadir = n // 2  # 14
    # Left disk: rotate idx to zenith (0), extract pos 1, shift 2..nadir left, insert at nadir
    L = left[idx:] + left[:idx]
    extracted = L[1]
    L = [L[0]] + L[2 : nadir + 1] + [extracted] + L[nadir + 1 :]
    # Right disk: rotate idx to zenith (0), rotate 1 left, extract pos 2, shift 3..nadir left, insert at nadir
    R = right[idx:] + right[:idx]
    R = R[1:] + R[:1]
    extracted_r = R[2]
    R = R[:2] + R[3 : nadir + 1] + [extracted_r] + R[nadir + 1 :]
    return L, R


def chaocipher_encrypt(pt: Sequence[int], left_init: Sequence[int], right_init: Sequence[int]) -> list[int]:
    L = list(left_init)
    R = list(right_init)
    out = []
    for p in pt:
        idx = R.index(p % MOD)
        out.append(L[idx])
        L, R = _permute_chao(L, R, idx)
    return out


def chaocipher_decrypt(ct: Sequence[int], left_init: Sequence[int], right_init: Sequence[int]) -> list[int]:
    L = list(left_init)
    R = list(right_init)
    out = []
    for c in ct:
        idx = L.index(c % MOD)
        out.append(R[idx])
        L, R = _permute_chao(L, R, idx)
    return out


def _keyed_alphabet(keyword: str, reverse: bool = False) -> list[int]:
    base = list(range(MOD)) if not reverse else list(reversed(range(MOD)))
    seen: list[int] = []
    for x in latin_to_indices(keyword) + base:
        if x not in seen:
            seen.append(x)
    return seen


def sweep_chaocipher(ct_idxs: Sequence[int], scorer: GPScorer, top_k: int = 8) -> tuple[int, list[dict]]:
    keywords = [
        "", "DIVINITY", "INTUS", "PRIMUS", "INSTAR", "CICADA", "FIRFUMFERENFE",
        "WISDOM", "PARABLE", "PILGRIM", "EMERGENCE", "TRUTH", "KNOWLEDGE",
    ]
    alphs: list[tuple[str, list[int]]] = []
    for kw in keywords:
        alphs.append((f"{kw or 'GP13'}_fwd", _keyed_alphabet(kw, False)))
        alphs.append((f"{kw or 'GP14'}_rev", _keyed_alphabet(kw, True)))

    n_tests = 0
    best: list[tuple[float, dict]] = []
    for ln, la in alphs:
        for rn, ra in alphs:
            pt = chaocipher_decrypt(ct_idxs, la, ra)
            sc = scorer.score_bigram(pt)
            n_tests += 1
            if len(best) < top_k or sc > best[0][0]:
                best.append(
                    (
                        sc,
                        {
                            "family": "chaocipher",
                            "label": f"chao:L={ln}:R={rn}",
                            "bi_score": round(sc, 5),
                            "preview": indices_to_latin(pt[:90]),
                        },
                    )
                )
                best.sort(key=lambda x: x[0])
                if len(best) > top_k:
                    best.pop(0)
    return n_tests, [x for _, x in sorted(best, key=lambda t: -t[0])]


# ---------------------------------------------------------------------------
# 4. Hill Cipher 2x2 mod 29 — Word-Boundary Crib-Drag
# ---------------------------------------------------------------------------
def _mat2_inv_mod29(m: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    a, b, c, d = m
    det = (a * d - b * c) % MOD
    if det == 0:
        return None
    inv_det = pow(det, -1, MOD)
    return ((d * inv_det) % MOD, (-b * inv_det) % MOD, (-c * inv_det) % MOD, (a * inv_det) % MOD)


def _mat2_mul_mod29(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        (a[0] * b[0] + a[1] * b[2]) % MOD,
        (a[0] * b[1] + a[1] * b[3]) % MOD,
        (a[2] * b[0] + a[3] * b[2]) % MOD,
        (a[2] * b[1] + a[3] * b[3]) % MOD,
    )


def hill2_decrypt(ct_idxs: Sequence[int], inv_m: tuple[int, int, int, int]) -> np.ndarray:
    a, b, c, d = inv_m
    arr = np.asarray(ct_idxs, dtype=np.int64) % MOD
    m = (len(arr) // 2) * 2
    x0 = arr[0:m:2]
    x1 = arr[1:m:2]
    out = np.empty(m, dtype=np.int64)
    out[0::2] = (a * x0 + b * x1) % MOD
    out[1::2] = (c * x0 + d * x1) % MOD
    return out


def hill2_crib_drag(
    ct_idxs: Sequence[int],
    word_boundaries: Sequence[int],
    scorer: GPScorer,
    top_k: int = 10,
) -> tuple[int, list[dict]]:
    """Algebraically solve Hill 2x2 mod 29 via high-probability English/Cicada 4+ rune cribs."""
    cribs_txt = [
        "WITHIN", "DIVINITY", "PILGRIM", "BELIEVE", "NOTHING", "WARNING",
        "KNOWLEDGE", "WISDOM", "THEREFORE", "THINGS", "BECAUSE", "SURFACE",
        "INSTAR", "EMERGE", "FIND", "THAT", "THIS", "FROM", "HAVE", "WITH",
        "TRUTH", "LIGHT", "BOOK", "EVERY", "GREAT", "SHED", "PATH", "SEEK",
    ]
    cribs = [latin_to_indices(w) for w in cribs_txt if len(latin_to_indices(w)) >= 4]
    n = len(ct_idxs)
    wb_set = set(word_boundaries)
    n_tests = 0
    best: list[tuple[float, dict]] = []

    for crib in cribs:
        L = len(crib)
        for pos in range(0, min(n - L, 200)):
            # Only align at real word boundaries (dramatically reduces false hits)
            if pos not in wb_set:
                continue
            # Use two aligned 2-rune blocks starting at even index >= pos
            p_start = pos if pos % 2 == 0 else pos + 1
            if p_start + 4 > pos + L or p_start + 4 > n:
                continue
            off = p_start - pos
            P = (crib[off], crib[off + 2], crib[off + 1], crib[off + 3])
            C = (ct_idxs[p_start], ct_idxs[p_start + 2], ct_idxs[p_start + 1], ct_idxs[p_start + 3])
            inv_C = _mat2_inv_mod29(C)
            if inv_C is None:
                continue
            inv_K = _mat2_mul_mod29(P, inv_C)
            # Check invertibility
            if _mat2_inv_mod29(inv_K) is None:
                continue
            pt = hill2_decrypt(ct_idxs, inv_K)
            sc = scorer.score_bigram(pt)
            n_tests += 1
            if len(best) < top_k or sc > best[0][0]:
                best.append(
                    (
                        sc,
                        {
                            "family": "hill2x2",
                            "label": f"hill2:pos={pos}:crib={indices_to_latin(crib)}:invK={inv_K}",
                            "bi_score": round(sc, 5),
                            "preview": indices_to_latin(pt[:90].tolist()),
                        },
                    )
                )
                best.sort(key=lambda x: x[0])
                if len(best) > top_k:
                    best.pop(0)
    return n_tests, [x for _, x in sorted(best, key=lambda t: -t[0])]


# ---------------------------------------------------------------------------
# 5. Word-sum / Number-driven engine (per 2016 PGP clue)
# ---------------------------------------------------------------------------
def sweep_word_number_engines(
    ct_words: Sequence[Sequence[int]],
    scorer: GPScorer,
    top_k: int = 8,
) -> tuple[int, list[dict]]:
    """Test word-length, previous-word-sum, and previous-word-prime-sum shift engines."""
    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _keep(label: str, out: list[int]) -> None:
        nonlocal best, n_tests
        n_tests += 1
        sc = scorer.score_bigram(out)
        if len(best) < top_k or sc > best[0][0]:
            best.append(
                (
                    sc,
                    {
                        "family": "word_number",
                        "label": label,
                        "bi_score": round(sc, 5),
                        "preview": indices_to_latin(out[:90]),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    for s in range(MOD):
        # A) Shift each word by its own length + s
        out_len = [((x - len(w) - s) % MOD) for w in ct_words for x in w]
        _keep(f"word_own_len:sub:s={s}", out_len)
        out_len_add = [((x + len(w) + s) % MOD) for w in ct_words for x in w]
        _keep(f"word_own_len:add:s={s}", out_len_add)

        # B) Shift each word by previous word index sum + s
        out_ps = []
        prev_sum = 0
        for w in ct_words:
            for x in w:
                out_ps.append((x - prev_sum - s) % MOD)
            prev_sum = sum(w) % MOD
        _keep(f"prev_word_sum:sub:s={s}", out_ps)

        # C) Shift each word by previous word PRIME sum + s
        out_pp = []
        prev_psum = 0
        for w in ct_words:
            for x in w:
                out_pp.append((x - prev_psum - s) % MOD)
            prev_psum = sum(IDX_TO_PRIME[x] for x in w) % MOD
        _keep(f"prev_word_primesum:sub:s={s}", out_pp)

        # D) Cumulative rune prime sum shift
        out_cp = []
        acc = 0
        for w in ct_words:
            for x in w:
                out_cp.append((x - acc - s) % MOD)
                acc = (acc + IDX_TO_PRIME[x]) % MOD
        _keep(f"cum_ct_primesum:sub:s={s}", out_cp)

    return n_tests, [x for _, x in sorted(best, key=lambda t: -t[0])]
