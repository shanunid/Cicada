"""Phase D: Fast vectorized running-key scanner over Cicada-2012/2014 public-domain book corpora."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from gematria import MOD, apply_shift_stream, indices_to_latin, latin_to_indices
from score.scorer import GPScorer


def scan_running_key_numpy(
    ct_idxs: Sequence[int],
    corpus_idxs: Sequence[int],
    corpus_name: str,
    scorer: GPScorer,
    modes: tuple[str, ...] = ("sub", "add", "atbash_sub", "beaufort"),
    skip_f: bool = True,
    chunk_size: int = 8192,
    top_k: int = 10,
    prefix_len: int = 64,
) -> tuple[int, list[dict]]:
    """Fast 2-stage vectorized NumPy sliding-window running-key scan across a corpus.

    Stage 1 scores the first `prefix_len` runes (typically 64) with bigram log-prob;
    Stage 2 verifies the top candidates per chunk on the full ciphertext length.
    """
    ct_full = np.asarray(ct_idxs, dtype=np.int64) % MOD
    ct = ct_full[: min(len(ct_full), prefix_len)]
    corp = np.asarray(corpus_idxs, dtype=np.int64) % MOD
    L = len(ct)
    M = len(corp)
    if L < 4 or M < L:
        return 0, []

    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _keep(score: float, label: str, pt_arr: np.ndarray, offset: int) -> None:
        nonlocal best
        if len(best) < top_k or score > best[0][0]:
            best.append(
                (
                    score,
                    {
                        "phase": "D",
                        "corpus": corpus_name,
                        "offset": int(offset),
                        "label": label,
                        "bi_score": round(score, 5),
                        "uni_score": round(scorer.score_unigram(pt_arr), 5),
                        "preview": indices_to_latin(pt_arr[:90].tolist()),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    # Precompute skip-F mapping on prefix: where ct[i] == 0 (F), emit 0 unchanged and hold key index
    skip_variants: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("noskip", np.zeros(L, dtype=bool), np.arange(L, dtype=np.int64)),
    ]
    if skip_f:
        is_f = ct == 0
        k_pos = np.cumsum(~is_f) - 1
        k_pos = np.maximum(k_pos, 0)
        if np.any(is_f):
            skip_variants.append(("skipF", is_f, k_pos))

    for sk_name, is_f, k_pos in skip_variants:
        max_off = M - (int(k_pos[-1]) + 1) + 1
        if max_off <= 0:
            continue
        for start in range(0, max_off, chunk_size):
            end = min(max_off, start + chunk_size)
            offs = np.arange(start, end, dtype=np.int64)[:, None]  # (B, 1)
            key_win = corp[offs + k_pos[None, :]]  # (B, L)

            for mode in modes:
                if mode == "sub":
                    pt = (ct[None, :] - key_win) % MOD
                elif mode == "add":
                    pt = (ct[None, :] + key_win) % MOD
                elif mode == "atbash_sub":
                    pt = (28 - ct[None, :] - key_win) % MOD
                elif mode == "beaufort":
                    pt = (key_win - ct[None, :]) % MOD
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                if sk_name == "skipF":
                    pt[:, is_f] = 0

                scores = scorer.score_batch_bigram(pt)
                n_tests += len(scores)
                if len(best) < top_k:
                    top_local = np.argsort(-scores)[:top_k]
                else:
                    thr = best[0][0]
                    cand = np.flatnonzero(scores > thr)
                    if cand.size == 0:
                        continue
                    top_local = cand[np.argsort(-scores[cand])[:top_k]]
                for idx in top_local:
                    off_abs = start + int(idx)
                    # Stage 2: verify full ciphertext if longer than prefix
                    if len(ct_full) > L:
                        sk_set = frozenset({0}) if sk_name == "skipF" else frozenset()
                        full_pt = np.asarray(
                            apply_shift_stream(
                                ct_full.tolist(),
                                corp[off_abs : off_abs + len(ct_full) + 10].tolist(),
                                mode=mode,
                                skip_runes=sk_set,
                            ),
                            dtype=np.int64,
                        )
                        full_score = scorer.score_bigram(full_pt)
                        _keep(
                            float(full_score),
                            f"rkey:{corpus_name}:{mode}:{sk_name}:off={off_abs}",
                            full_pt,
                            off_abs,
                        )
                    else:
                        _keep(
                            float(scores[idx]),
                            f"rkey:{corpus_name}:{mode}:{sk_name}:off={off_abs}",
                            pt[idx],
                            off_abs,
                        )

    results = [info for _, info in sorted(best, key=lambda x: -x[0])]
    return n_tests, results


def load_corpora_dir(corpora_dir: Path) -> dict[str, list[int]]:
    """Load all .txt files inside corpora_dir and convert to GP indices."""
    out: dict[str, list[int]] = {}
    if not corpora_dir.exists():
        return out
    for p in sorted(corpora_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore")
        idxs = latin_to_indices(text)
        if len(idxs) >= 50:
            out[p.stem] = idxs
    return out
