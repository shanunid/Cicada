"""Iteration 2: Doublet-suppressing & state-machine models + expanded Phase D (word-level, prime-value, multi-skip)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from gematria import (
    IDX_TO_LATIN,
    IDX_TO_PRIME,
    MOD,
    apply_shift_stream,
    indices_to_latin,
    latin_to_indices,
    latin_words_to_indices,
    tokenize_runes,
)
from attacks.phase_d_running_key import scan_running_key_numpy
from score.scorer import GPScorer, build_default_scorer, doublet_rate, index_of_coincidence


def run_doublet_state_models(
    ct_idxs: Sequence[int],
    scorer: GPScorer,
    top_k: int = 12,
) -> tuple[int, list[dict]]:
    """Test stateful / doublet-suppressing families that can explain diag/off_diag ≈ 0.187."""
    c = np.asarray(ct_idxs, dtype=np.int64) % MOD
    n = len(c)
    n_tests = 0
    best: list[tuple[float, dict]] = []

    def _keep(score: float, label: str, arr: np.ndarray) -> None:
        nonlocal best
        if len(best) < top_k or score > best[0][0]:
            best.append(
                (
                    score,
                    {
                        "family": "state_doublet",
                        "label": label,
                        "bi_score": round(score, 5),
                        "uni_score": round(scorer.score_unigram(arr), 5),
                        "ioc": round(index_of_coincidence(arr), 5),
                        "dbl": round(doublet_rate(arr), 5),
                        "preview": indices_to_latin(arr[:90].tolist()),
                    },
                )
            )
            best.sort(key=lambda x: x[0])
            if len(best) > top_k:
                best.pop(0)

    # 1. Generalized 1st-order linear CT feedback: p[i] = (c[i] - a*c[i-1] - b) mod 29
    #    (covers running-sum c[i]=c[i-1]+p[i], weighted autokey CT, diff1, etc.)
    for a in range(1, MOD):
        base = (c[1:] - a * c[:-1]) % MOD
        for b in range(MOD):
            pt = (base - b) % MOD
            n_tests += 1
            _keep(scorer.score_bigram(pt), f"ct_fb1:a={a},b={b}", pt)

    # 2. Generalized 1st-order inverted feedback: p[i] = (a*c[i] - c[i-1] - b) mod 29
    for a in range(2, MOD):
        base = (a * c[1:] - c[:-1]) % MOD
        for b in range(MOD):
            pt = (base - b) % MOD
            n_tests += 1
            _keep(scorer.score_bigram(pt), f"ct_inv1:a={a},b={b}", pt)

    # 3. 2nd-order linear CT feedback (common coefficients ±1, ±2, ±3, ±4)
    if n >= 5:
        coefs = (-3, -2, -1, 1, 2, 3)
        for a in coefs:
            for b in coefs:
                base = (c[2:] - a * c[1:-1] - b * c[:-2]) % MOD
                for d in range(MOD):
                    pt = (base - d) % MOD
                    n_tests += 1
                    _keep(scorer.score_bigram(pt), f"ct_fb2:a={a},b={b},d={d}", pt)

    # 4. Mod-28 no-repeat step inverse: d = (c[i] - c[i-1]) % 29; skip d==0 (treat as F/0 or hold),
    #    map d in 1..28 -> (d - 1) in 0..27, then try all Caesar shifts mod 28/29 and affine mod 29
    d1 = (c[1:] - c[:-1]) % MOD
    d1_m1 = np.where(d1 == 0, 0, d1 - 1)
    for s in range(MOD):
        pt = (d1_m1 - s) % MOD
        n_tests += 1
        _keep(scorer.score_bigram(pt), f"mod28_m1:s={s}", pt)
        # Also test multiplying diff1 by inverse mod 29 (scalar scaling of diff1)
        if s >= 1:
            pt_mul = (s * d1) % MOD
            n_tests += 1
            _keep(scorer.score_bigram(pt_mul), f"diff1_mul:k={s}", pt_mul)

    # 5. Playfair-like / digraph substitution check: evaluate IoC of BIGRAM pairs (c[2i], c[2i+1])
    #    (logged directly into metadata rather than bigram-scored)
    even_pairs = [(int(c[i]), int(c[i + 1])) for i in range(0, n - 1, 2)]
    odd_pairs = [(int(c[i]), int(c[i + 1])) for i in range(1, n - 1, 2)]
    n_tests += 2
    from collections import Counter

    def _pair_ioc(pairs: list[tuple[int, int]]) -> float:
        m = len(pairs)
        if m < 2:
            return 0.0
        cnt = Counter(pairs)
        return sum(v * (v - 1) for v in cnt.values()) / (m * (m - 1))

    meta = {
        "pair_ioc_even": round(_pair_ioc(even_pairs), 6),
        "pair_ioc_odd": round(_pair_ioc(odd_pairs), 6),
        "pair_ioc_uniform_841": round(1.0 / (MOD * MOD), 6),
        "diff1_ioc": round(index_of_coincidence(d1), 5),
        "diff1_zero_rate": round(float(np.mean(d1 == 0)), 5),
    }

    # 6. Index-coupled running shift: c[i] = (p[i] + c[i-1] + k*i + b) mod 29
    idx = np.arange(1, n, dtype=np.int64)
    for k in range(1, MOD):
        base = (c[1:] - c[:-1] - k * idx) % MOD
        for b in range(MOD):
            pt = (base - b) % MOD
            n_tests += 1
            _keep(scorer.score_bigram(pt), f"diff1_prog:k={k},b={b}", pt)

    # 7. Cumulative-product-free alternating sign feedback: p[i] = (c[i] + (-1)^i * c[i-1] - b) mod 29
    signs = np.where(idx % 2 == 0, 1, -1)
    alt = (c[1:] - signs * c[:-1]) % MOD
    for b in range(MOD):
        pt = (alt - b) % MOD
        n_tests += 1
        _keep(scorer.score_bigram(pt), f"alt_fb:b={b}", pt)

    results = [info for _, info in sorted(best, key=lambda x: -x[0])]
    if results:
        results[0]["digraph_meta"] = meta
    return n_tests, results


def build_key_variants_from_text(text: str) -> dict[str, list[int]]:
    """Build char-level, prime-value, totient-value, and word-level keystreams from a book."""
    char_idxs = latin_to_indices(text)
    words = latin_words_to_indices(text)
    out: dict[str, list[int]] = {}
    if len(char_idxs) >= 100:
        out["char"] = char_idxs
        out["prime_mod29"] = [IDX_TO_PRIME[i] % MOD for i in char_idxs]
        out["phi_mod29"] = [(IDX_TO_PRIME[i] - 1) % MOD for i in char_idxs]
    if len(words) >= 100:
        out["word_first"] = [w[0] for w in words]
        out["word_last"] = [w[-1] for w in words]
        out["word_len"] = [len(w) % MOD for w in words]
        out["word_sum"] = [sum(w) % MOD for w in words]
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    corpora_dir = root / "corpora"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = reports_dir / "iter2_ledger.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()

    # Load all corpora available
    corpus_texts: dict[str, str] = {}
    for pfile in sorted(corpora_dir.glob("*.txt")):
        txt = pfile.read_text(encoding="utf-8", errors="ignore")
        if len(txt) > 500:
            corpus_texts[pfile.stem] = txt
    # Also include Instar / 2012-2013 docs if present
    for extra in [
        root / "sources" / "scream314" / "2012.md",
        root / "sources" / "scream314" / "2013.md",
    ]:
        if extra.exists():
            corpus_texts[f"doc_{extra.stem}"] = extra.read_text(encoding="utf-8", errors="ignore")

    # Build scorer trained on all loaded English texts
    scorer = build_default_scorer([t[:150000] for t in corpus_texts.values()])
    print(f"[SCORER] tokens={scorer.trained_tokens} vocab={len(scorer.word_vocab_min3)} corpora={list(corpus_texts.keys())}")

    # Primary target: LP2 0.jpg-2.jpg (729 runes) + LP2 3.jpg/1 (119 runes) + LP2 3.jpg/2-6.jpg/1 (693 runes)
    targets = [
        ("LP2_0_2_overall_17_19", "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"),
        ("LP2_3_1_overall_20_1", "20.jpg/1 - 3.jpg/1"),
        ("LP2_3_2_6_1_overall_20_2_23_1", "20.jpg/2-23.jpg/1 - 3.jpg/2-6.jpg/1"),
    ]

    md_lines = [
        "# Liber Primus Iterasi 2 — Hasil Eksperimen",
        "",
        f"Korpus aktif (`{len(corpus_texts)}`): `{', '.join(corpus_texts.keys())}`",
        "",
    ]

    grand_total = 0
    for tag, rng in targets:
        p = [x for x in pages if x["range"] == rng][0]
        st = tokenize_runes(p["raw_runes"])
        print(f"\n=== TARGET {tag} ({len(st.indices)} runes) ===")
        md_lines.append(f"## Target: `{tag}` (`{rng}`, {len(st.indices)} runes)")

        # Part 1: Doublet-suppressing & state-machine models
        t0 = time.perf_counter()
        nt_s, top_s = run_doublet_state_models(st.indices, scorer, top_k=10)
        dt_s = time.perf_counter() - t0
        grand_total += nt_s
        meta = top_s[0].get("digraph_meta", {}) if top_s else {}
        print(f"  [State/Doublet] tests={nt_s:,} time={dt_s:.2f}s best={top_s[0]['bi_score']} ({top_s[0]['label']}) meta={meta}")
        md_lines.append(f"- **State/Doublet Models**: `{nt_s:,}` tes (`{dt_s:.2f}s`) | best `bi={top_s[0]['bi_score']}` `{top_s[0]['label']}`")
        md_lines.append(f"  - digraph/diff meta: `{meta}`")
        md_lines.append(f"  - preview: `{top_s[0]['preview']}`")
        with ledger_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps({"target": tag, "family": "state_doublet", "tests": nt_s, "sec": round(dt_s, 2), "meta": meta, "top3": top_s[:3]}) + "\n")

        # Part 2: Expanded Phase D (char, prime_mod29, phi_mod29, word_first, word_last, word_len, word_sum)
        # To keep CPU cool & runtime bounded, cap very huge books (like full KJV) to first 250k runes for word/prime variants
        # while still scanning Genesis + early major books completely!
        t0 = time.perf_counter()
        d_total = 0
        d_best: list[dict] = []
        for cname, ctxt in corpus_texts.items():
            variants = build_key_variants_from_text(ctxt)
            # Skip noisy markdown word-level variants on doc_2012/doc_2013
            if cname.startswith("doc_"):
                variants = {k: v for k, v in variants.items() if k in ("char", "prime_mod29")}
            for vname, kseq in variants.items():
                # Skip char variant for the 4 books we ALREADY scanned completely in Iter 1!
                if vname == "char" and cname in (
                    "blake_marriage_heaven_hell",
                    "emerson_essays_first",
                    "mabinogion_guest",
                    "tennyson_poems",
                ):
                    continue
                # Bound huge books (KJV full ~3.4M GP runes) to first 200k runes (covers full Genesis!)
                kseq_use = kseq[:200000] if len(kseq) > 200000 else kseq
                nt, top = scan_running_key_numpy(
                    st.indices,
                    kseq_use,
                    f"{cname}:{vname}",
                    scorer,
                    skip_f=True,
                    top_k=3,
                    chunk_size=16384,
                    prefix_len=48,
                )
                d_total += nt
                d_best.extend(top)
            print(f"    -> scanned {cname} (cum tests={d_total:,})", flush=True)
        d_best.sort(key=lambda x: -x["bi_score"])
        dt_d = time.perf_counter() - t0
        grand_total += d_total
        print(f"  [Expanded Phase D] tests={d_total:,} time={dt_d:.2f}s best={d_best[0]['bi_score']} ({d_best[0]['label']})")
        md_lines.append(f"- **Expanded Phase D (First Books + Prime/Totient + Word-Level)**: `{d_total:,}` tes (`{dt_d:.2f}s`) | best `bi={d_best[0]['bi_score']}` `{d_best[0]['label']}`")
        md_lines.append(f"  - preview: `{d_best[0]['preview']}`")
        md_lines.append("")
        with ledger_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps({"target": tag, "family": "expanded_phase_d", "tests": d_total, "sec": round(dt_d, 2), "top5": d_best[:5]}) + "\n")

    md_lines.append(f"**Grand Total Iterasi 2:** `{grand_total:,}` pengujian dekoder.")
    (reports_dir / "iter2_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Grand total Iter 2 tests = {grand_total:,}")


if __name__ == "__main__":
    main()
