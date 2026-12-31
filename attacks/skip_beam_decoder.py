"""Skip-aware beam-search decoder over (ct_pos i, key_pos j) for Liber Primus LP2.

Handles hidden dynamic key-skip (rejection loops / soft no-repeat) and key-hold
(F-skip / unshifted runes) that completely blind rigid 1:1 decoders.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from gematria import MOD, indices_to_latin
from score.scorer import GPScorer


def _transform(c: int, k: int, mode: str) -> int:
    if mode == "sub":
        return (c - k) % MOD
    if mode == "add":
        return (c + k) % MOD
    if mode == "atbash_sub":
        return (28 - c - k) % MOD
    if mode == "beaufort":
        return (k - c) % MOD
    raise ValueError(f"Unknown mode: {mode}")


def beam_decode_skip_aware(
    ct: Sequence[int],
    key: Sequence[int],
    scorer: GPScorer,
    mode: str = "sub",
    beam_width: int = 96,
    max_key_skip: int = 2,
    skip_penalty: float = 3.2,
    hold_penalty: float = 3.6,
    use_trigram: bool = False,
) -> dict:
    """Beam-search decoder allowing:
      - Normal step:  (i+1, j+1), emit transform(c[i], k[j])
      - Key-hold:     (i+1, j),   emit c[i] unchanged, pay hold_penalty
      - Key-skip s:   (i+1, j+1+s) for s in 1..max_key_skip, pay skip_penalty * s
    """
    n = len(ct)
    m = len(key)
    if n == 0 or m == 0:
        return {"score": -999.0, "norm_score": -99.0, "n_skips": 0, "n_holds": 0, "pt": [], "preview": "", "ops": []}

    uni = scorer.uni_logp
    bi = scorer.bi_logp
    tri = scorer.tri_logp

    # State dict: (j, p_prev) -> (score, path_id) for compact memory & fast pruning
    # Store backpointers as tuples: (parent_id, emitted_rune, op_code)  op: 0=normal, >0=skip s, -1=hold
    nodes: list[tuple[int, int, int]] = [(-1, -1, 0)]
    beam: list[tuple[float, int, int, int, int, int]] = [
        # (score, j, p_prev, p_prev2, node_id, n_skips)
        (0.0, 0, -1, -1, 0, 0)
    ]

    for i in range(n):
        c = ct[i] % MOD
        next_states: dict[tuple[int, int], tuple[float, int, int, int, int, int]] = {}
        # Expand each beam state
        for score, j, p1, p2, nid, nsk in beam:
            # 1) Normal + key-skip transitions (consume 1+s key runes)
            for s in range(0, max_key_skip + 1):
                jk = j + s
                if jk >= m:
                    break
                k = key[jk] % MOD
                p = _transform(c, k, mode)
                if p1 < 0:
                    lp = float(uni[p])
                elif use_trigram and p2 >= 0:
                    lp = float(tri[p2, p1, p])
                else:
                    lp = float(bi[p1, p])
                pen = skip_penalty * s if s > 0 else 0.0
                ns = score + lp - pen
                nj = jk + 1
                state_key = (nj, p)
                cur = next_states.get(state_key)
                if cur is None or ns > cur[0]:
                    # Lazy parent reference stored as (nid, p, s)
                    next_states[state_key] = (ns, nj, p, p1, (nid, p, s), nsk + (1 if s > 0 else 0))

            # 2) Key-hold transition (emit c unchanged, do not advance key)
            lp_h = float(uni[c] if p1 < 0 else (tri[p2, p1, c] if (use_trigram and p2 >= 0) else bi[p1, c]))
            ns_h = score + lp_h - hold_penalty
            state_key_h = (j, c)
            cur_h = next_states.get(state_key_h)
            if cur_h is None or ns_h > cur_h[0]:
                next_states[state_key_h] = (ns_h, j, c, p1, (nid, c, -1), nsk)

        if not next_states:
            break
        # Keep top beam_width candidates
        cands = sorted(next_states.values(), key=lambda x: -x[0])[:beam_width]
        beam = []
        for ns, nj, p, p1, node_data, nsk in cands:
            new_id = len(nodes)
            nodes.append(node_data)
            beam.append((ns, nj, p, p1, new_id, nsk))

    if not beam:
        return {"score": -999.0, "norm_score": -99.0, "n_skips": 0, "n_holds": 0, "pt": [], "preview": "", "ops": []}

    best_score, best_j, _, _, best_nid, _ = beam[0]
    # Backtrack
    pt: list[int] = []
    ops: list[int] = []
    cur_id = best_nid
    while cur_id > 0:
        par, emitted, op = nodes[cur_id]
        pt.append(emitted)
        ops.append(op)
        cur_id = par
    pt.reverse()
    ops.reverse()
    n_skips = sum(1 for o in ops if o > 0)
    n_holds = sum(1 for o in ops if o == -1)

    return {
        "score": round(best_score, 4),
        "norm_score": round(best_score / max(1, len(pt)), 4),
        "final_key_pos": best_j,
        "n_skips": n_skips,
        "n_holds": n_holds,
        "pt": pt,
        "preview": indices_to_latin(pt[:100]),
        "ops": ops,
    }


def calibrate_null_max(
    ct: Sequence[int],
    scorer: GPScorer,
    trials: int = 20,
    seed: int = 2026,
    beam_width: int = 64,
    max_key_skip: int = 2,
    skip_penalty: float = 3.2,
    hold_penalty: float = 3.6,
) -> dict[str, float]:
    """Measure the exact overfitting ceiling of beam_decode_skip_aware on uniform random keys."""
    rng = np.random.default_rng(seed)
    key_len = len(ct) + max_key_skip * 30 + 20
    scores = []
    for _ in range(trials):
        rk = rng.integers(0, MOD, size=key_len).tolist()
        res = beam_decode_skip_aware(
            ct, rk, scorer, mode="sub", beam_width=beam_width,
            max_key_skip=max_key_skip, skip_penalty=skip_penalty, hold_penalty=hold_penalty,
        )
        scores.append(res["norm_score"])
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "trials": trials,
        "null_mean": round(float(arr.mean()), 4),
        "null_std": round(float(arr.std()), 4),
        "null_max": round(float(arr.max()), 4),
    }
