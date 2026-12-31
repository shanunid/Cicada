"""Iteration 2b: Test ALL 29 alternate single-rune skips (0..28) on running-key books."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from gematria import IDX_TO_LATIN, MOD, apply_shift_stream, indices_to_latin, latin_to_indices, tokenize_runes
from score.scorer import GPScorer, build_default_scorer


def scan_all_skips_for_corpus(
    ct_idxs: list[int],
    corp_idxs: list[int],
    corpus_name: str,
    scorer: GPScorer,
    prefix_len: int = 48,
    chunk_size: int = 16384,
) -> tuple[int, list[dict]]:
    ct_full = np.asarray(ct_idxs, dtype=np.int64) % MOD
    ct = ct_full[: min(len(ct_full), prefix_len)]
    corp = np.asarray(corp_idxs, dtype=np.int64) % MOD
    L = len(ct)
    M = len(corp)
    if M < L + 10:
        return 0, []

    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _keep(score: float, label: str, arr: np.ndarray, off: int) -> None:
        nonlocal best
        if len(best) < 5 or score > best[0][0]:
            best.append(
                (
                    score,
                    {
                        "label": label,
                        "bi_score": round(score, 5),
                        "offset": int(off),
                        "preview": indices_to_latin(arr[:90].tolist()),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > 5:
                best.pop(0)

    # Test every single rune r in 0..28 (skip 0=F already tested; test 1..28!)
    for r in range(1, MOD):
        is_r = ct == r
        if not np.any(is_r):
            continue
        k_pos = np.maximum(np.cumsum(~is_r) - 1, 0)
        max_off = M - (int(k_pos[-1]) + 1) + 1
        if max_off <= 0:
            continue
        rname = IDX_TO_LATIN[r]
        for start in range(0, max_off, chunk_size):
            end = min(max_off, start + chunk_size)
            offs = np.arange(start, end, dtype=np.int64)[:, None]
            key_win = corp[offs + k_pos[None, :]]
            for mode in ("sub", "add"):
                pt = (ct[None, :] - key_win) % MOD if mode == "sub" else (ct[None, :] + key_win) % MOD
                pt[:, is_r] = r
                scores = scorer.score_batch_bigram(pt)
                n_tests += len(scores)
                thr = best[0][0] if len(best) >= 5 else -99.0
                cand = np.flatnonzero(scores > thr)
                if cand.size == 0:
                    continue
                for idx in cand[np.argsort(-scores[cand])[:3]]:
                    off_abs = start + int(idx)
                    full_pt = np.asarray(
                        apply_shift_stream(
                            ct_full.tolist(),
                            corp[off_abs : off_abs + len(ct_full) + 20].tolist(),
                            mode=mode,
                            skip_runes=frozenset({r}),
                        ),
                        dtype=np.int64,
                    )
                    _keep(
                        float(scorer.score_bigram(full_pt)),
                        f"altskip:{corpus_name}:{mode}:skip_{rname}:off={off_abs}",
                        full_pt,
                        off_abs,
                    )

    return n_tests, [x for _, x in sorted(best, key=lambda t: -t[0])]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    target = [p for p in pages if p["range"] == "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"][0]
    ct_idxs = tokenize_runes(target["raw_runes"]).indices

    # Priority books for full 28 alternate skip-runes scan (char-level, capped 100k runes to keep runtime cool)
    priority = [
        "blake_marriage_heaven_hell",
        "tao_te_ching_legge",
        "liber_al_vel_legis",
        "gospel_of_thomas",
        "epic_of_gilgamesh_ast",
        "diamond_sutra_gemmell",
    ]
    texts = {}
    for name in priority:
        p = root / "corpora" / f"{name}.txt"
        if p.exists():
            texts[name] = p.read_text(encoding="utf-8", errors="ignore")
    scorer = build_default_scorer([t[:100000] for t in texts.values()])

    lines = ["# Iterasi 2b — Alternate Skip-Rune (`1..28`) pada `LP2 0.jpg–2.jpg`", ""]
    total = 0
    for name, txt in texts.items():
        corp = latin_to_indices(txt)[:100000]
        t0 = time.perf_counter()
        nt, top = scan_all_skips_for_corpus(ct_idxs, corp, name, scorer)
        dt = time.perf_counter() - t0
        total += nt
        best = top[0] if top else {"bi_score": -99, "label": "none", "preview": ""}
        print(f"  [AltSkip] {name}: tests={nt:,} time={dt:.2f}s best={best['bi_score']} ({best['label']})", flush=True)
        lines.append(f"- **`{name}`**: `{nt:,}` tes (`{dt:.2f}s`) | best `bi={best['bi_score']}` `{best['label']}`")
        lines.append(f"  - preview: `{best['preview']}`")
    lines.append(f"\n**Total Iterasi 2b:** `{total:,}` pengujian.")
    (root / "reports" / "iter2_alt_skips.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] AltSkip total={total:,}")


if __name__ == "__main__":
    main()
