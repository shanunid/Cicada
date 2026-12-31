"""Unified Phase 3 LP2 Engine Reverse-Engineering Runner (scales automatically on GitHub Actions)."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from attacks.phase3_engines import (
    hill2_crib_drag,
    simulate_rejection_engines,
    sweep_chaocipher,
    sweep_prngs,
    sweep_word_number_engines,
)
from attacks.skip_beam_decoder import beam_decode_skip_aware, calibrate_null_max
from gematria import apply_shift_stream, atbash, first_n_primes, indices_to_latin, latin_to_indices, tokenize_runes
from score.scorer import build_default_scorer


def _prng_worker(args: tuple[list[int], list[str], list[int]]) -> tuple[int, list[dict]]:
    ct_idxs, extra_texts, seeds = args
    sc = build_default_scorer(extra_texts)
    return sweep_prngs(ct_idxs, sc, seeds, top_k=5)


def _get_solved_lp1_texts(pages: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for p in pages:
        if p["status"] != "SOLVED":
            continue
        st = tokenize_runes(p["raw_runes"])
        if not st.indices:
            continue
        rng = p["range"]
        if "01.jpg" in rng:
            out["lp1_01_warning"] = atbash(st.indices)
        elif "03.jpg-04.jpg" in rng:
            out["lp1_03_04_welcome"] = apply_shift_stream(
                st.indices, latin_to_indices("DIVINITY"), mode="sub", skip_runes=frozenset({0}), skip_policy="skip_on_plaintext"
            )
        elif "05.jpg" in rng or "10.jpg-13.jpg" in rng or "16.jpg" in rng:
            out[f"lp1_plain_{p['row']}"] = st.indices
        elif "06.jpg-09.jpg/1" in rng:
            out["lp1_06_09_koan"] = [(28 - x - 3) % 29 for x in st.indices]
        elif "14.jpg-15.jpg" in rng:
            out["lp1_14_15_koan"] = apply_shift_stream(
                st.indices, latin_to_indices("FIRFUMFERENFE"), mode="sub", skip_runes=frozenset({0}), skip_policy="skip_on_plaintext"
            )
        elif "56.jpg - 73.jpg" in rng:
            pr = [(q - 1) % 29 for q in first_n_primes(len(st.indices) + 10)]
            out["lp2_56_end"] = apply_shift_stream(st.indices, pr, mode="sub")
        elif "57.jpg - 74.jpg" in rng:
            out["lp2_57_parable"] = st.indices
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-max", type=int, default=50000, help="Max sequential PRNG seed to scan")
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers (0 = auto CPU count)")
    parser.add_argument("--beam-width", type=int, default=96)
    args = parser.parse_args()

    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 1)
    root = Path(__file__).resolve().parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    corpora_dir = root / "corpora"

    corpus_texts: dict[str, str] = {}
    if corpora_dir.exists():
        for pfile in sorted(corpora_dir.glob("*.txt")):
            txt = pfile.read_text(encoding="utf-8", errors="ignore")
            if len(txt) > 500:
                corpus_texts[pfile.stem] = txt

    solved_streams = _get_solved_lp1_texts(pages)
    extra_texts = [t[:120000] for t in corpus_texts.values()] + [indices_to_latin(v) for v in solved_streams.values()]
    scorer = build_default_scorer(extra_texts)

    print(f"[INIT] workers={workers} | seed_max={args.seed_max} | corpora={len(corpus_texts)} | vocab={len(scorer.word_vocab_min3)}", flush=True)

    # 1. Rejection-loop simulator vs real LP2 (0.03448, 0.00665, 0.0340)
    sample_eng_txt = corpus_texts.get("mabinogion_guest", "")[:40000]
    eng_pt = latin_to_indices(sample_eng_txt) if sample_eng_txt else sum(solved_streams.values(), [])
    sim_rows = simulate_rejection_engines(eng_pt[:20000])

    # Build seed list (sequential 0..seed_max + Cicada famous constants)
    cicada_seeds = [
        0x7A35090F, 0x181F01E5, 1231507051321 & 0xFFFFFFFF,
        1388966400, 1357344000, 1325721600, 1451606400,  # Unix timestamps Jan 2012-2016
        33013301, 10331033, 761761, 167761, 845145127,
    ]
    all_seeds = sorted(set(range(0, args.seed_max + 1)) | set(cicada_seeds))

    targets = [
        ("LP2_0_2_overall_17_19", "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"),
        ("LP2_3_1_overall_20_1", "20.jpg/1 - 3.jpg/1"),
        ("LP2_3_2_6_1_overall_20_2_23_1", "20.jpg/2-23.jpg/1 - 3.jpg/2-6.jpg/1"),
    ]

    md: list[str] = [
        "# Fase 3 — Laporan Rekayasa Balik *Engine* LP2",
        "",
        "> **Versi Bahasa Awam:** Di tahap ini kita tidak lagi sekadar menebak kata kunci biasa. Kita menguji **mesin sandi yang berbeda** — generator angka acak (*PRNG*), *Chaocipher*, *Hill 2×2*, aturan jumlah angka kata, serta **dekoder pintar tahan lompatan (*skip-aware beam search*)** yang mampu membaca pesan walau ada huruf kunci yang dilompati.",
        "",
        f"- **Compute:** `{workers}` CPU worker(s) | `seed_max={args.seed_max:,}` | Korpus terverifikasi: `{len(corpus_texts)}`",
        "",
        "## 1. Simulasi *Rejection-Loop* vs Sidik Jari LP2 Asli",
        "| Model | IoC | `lag 1` | `lag 2` | `lag 3` |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in sim_rows:
        md.append(f"| `{r['model']}` | `{r['ioc']}` | `{r['lag1']}` | `{r['lag2']}` | `{r['lag3']}` |")
    md.append("")

    ledger_entries = []
    grand_tests = 0

    for tag, rng in targets:
        p = [x for x in pages if x["range"] == rng][0]
        st = tokenize_runes(p["raw_runes"])
        ct = st.indices
        print(f"\n=== TARGET {tag} ({len(ct)} runes) ===", flush=True)
        md.append(f"## Target: `{tag}` (`{rng}`, {len(ct)} runes)")

        # A) Parallel PRNG sweep
        t0 = time.perf_counter()
        chunks = [all_seeds[i::workers] for i in range(workers)]
        prng_tests = 0
        prng_best: list[dict] = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for nt, top in ex.map(_prng_worker, [(ct, [t[:50000] for t in extra_texts[:6]], ch) for ch in chunks]):
                    prng_tests += nt
                    prng_best.extend(top)
        else:
            prng_tests, prng_best = sweep_prngs(ct, scorer, all_seeds, top_k=5)
        prng_best.sort(key=lambda x: -x["bi_score"])
        dt_p = time.perf_counter() - t0
        grand_tests += prng_tests
        print(f"  [PRNG] tests={prng_tests:,} time={dt_p:.2f}s best={prng_best[0]['bi_score']} ({prng_best[0]['label']})", flush=True)
        md.append(f"- **PRNG Sweep (LCG + xorshift32)**: `{prng_tests:,}` tes (`{dt_p:.2f}s`) | best `bi={prng_best[0]['bi_score']}` `{prng_best[0]['label']}`")
        md.append(f"  - preview: `{prng_best[0]['preview']}`")

        # B) Chaocipher mod 29
        t0 = time.perf_counter()
        ch_tests, ch_best = sweep_chaocipher(ct, scorer, top_k=5)
        dt_c = time.perf_counter() - t0
        grand_tests += ch_tests
        print(f"  [Chaocipher] tests={ch_tests:,} time={dt_c:.2f}s best={ch_best[0]['bi_score']} ({ch_best[0]['label']})", flush=True)
        md.append(f"- **Chaocipher (mod 29)**: `{ch_tests:,}` tes (`{dt_c:.2f}s`) | best `bi={ch_best[0]['bi_score']}` `{ch_best[0]['label']}`")

        # C) Hill 2x2 mod 29 word-boundary crib-drag
        t0 = time.perf_counter()
        h_tests, h_best = hill2_crib_drag(ct, st.word_boundaries, scorer, top_k=5)
        dt_h = time.perf_counter() - t0
        grand_tests += h_tests
        hb = h_best[0] if h_best else {"bi_score": -99, "label": "none", "preview": ""}
        print(f"  [Hill 2x2] tests={h_tests:,} time={dt_h:.2f}s best={hb['bi_score']} ({hb['label']})", flush=True)
        md.append(f"- **Hill 2×2 mod 29 (Crib-Drag)**: `{h_tests:,}` tes (`{dt_h:.2f}s`) | best `bi={hb['bi_score']}` `{hb['label']}`")

        # D) Word-sum / prime-sum engines (2016 PGP clue)
        t0 = time.perf_counter()
        w_tests, w_best = sweep_word_number_engines(st.words, scorer, top_k=5)
        dt_w = time.perf_counter() - t0
        grand_tests += w_tests
        print(f"  [Word/Number] tests={w_tests:,} time={dt_w:.2f}s best={w_best[0]['bi_score']} ({w_best[0]['label']})", flush=True)
        md.append(f"- **Word/Number Engines**: `{w_tests:,}` tes (`{dt_w:.2f}s`) | best `bi={w_best[0]['bi_score']}` `{w_best[0]['label']}`")

        # E) Skip-Aware Beam-Search on first 96 runes vs null-max baseline!
        ct_beam = ct[: min(len(ct), 96)]
        t0 = time.perf_counter()
        null_cal = calibrate_null_max(
            ct_beam, scorer, trials=15, beam_width=min(64, args.beam_width),
            max_key_skip=2, skip_penalty=3.2, hold_penalty=3.6,
        )
        beam_candidates = []
        # Test keystreams: solved LP1 + LP2/56-57 + primes/totient + opening of all loaded ancient/Cicada books
        beam_keys: dict[str, list[int]] = {}
        for kname, kvals in solved_streams.items():
            if len(kvals) >= 40:
                beam_keys[kname] = kvals
        pr = first_n_primes(len(ct_beam) + 200)
        beam_keys["primes_mod29"] = [q % 29 for q in pr]
        beam_keys["totient_mod29"] = [(q - 1) % 29 for q in pr]
        for cname, ctxt in corpus_texts.items():
            ci = latin_to_indices(ctxt[:3000])
            if len(ci) >= len(ct_beam) + 40:
                beam_keys[f"book:{cname}:start"] = ci

        beam_tests = 0
        for bkname, bkvals in beam_keys.items():
            for mode in ("sub", "add"):
                res = beam_decode_skip_aware(
                    ct_beam, bkvals, scorer, mode=mode, beam_width=args.beam_width,
                    max_key_skip=2, skip_penalty=3.2, hold_penalty=3.6,
                )
                beam_tests += 1
                beam_candidates.append({"key": bkname, "mode": mode, **res})
        beam_candidates.sort(key=lambda x: -x["norm_score"])
        dt_b = time.perf_counter() - t0
        grand_tests += beam_tests
        bb = beam_candidates[0]
        beats_null = bb["norm_score"] > null_cal["null_max"] + 0.35
        print(
            f"  [Skip-Beam] keys={beam_tests} time={dt_b:.2f}s null_max={null_cal['null_max']} best={bb['norm_score']} "
            f"({bb['key']}:{bb['mode']}, skips={bb['n_skips']}, holds={bb['n_holds']}, beats_null={beats_null})",
            flush=True,
        )
        md.append(
            f"- **Skip-Aware Beam Search** (`{beam_tests}` kunci, `{dt_b:.2f}s`): "
            f"ambang acak `null_max={null_cal['null_max']}` (`mean={null_cal['null_mean']}`) | "
            f"terbaik `{bb['norm_score']}` (`{bb['key']}:{bb['mode']}`, skips=`{bb['n_skips']}`, holds=`{bb['n_holds']}`, **beats_null={beats_null}**)"
        )
        md.append(f"  - preview: `{bb['preview']}`")
        md.append("")

        ledger_entries.append({
            "target": tag,
            "prng": {"tests": prng_tests, "top3": prng_best[:3]},
            "chaocipher": {"tests": ch_tests, "top3": ch_best[:3]},
            "hill2": {"tests": h_tests, "top3": h_best[:3]},
            "word_num": {"tests": w_tests, "top3": w_best[:3]},
            "skip_beam": {"tests": beam_tests, "null": null_cal, "top5": [{k: v for k, v in x.items() if k not in ("pt", "ops")} for x in beam_candidates[:5]]},
        })

    md.append(f"**Grand Total Fase 3:** `{grand_tests:,}` pengujian.")
    (reports_dir / "phase3_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (reports_dir / "phase3_ledger.json").write_text(json.dumps(ledger_entries, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 3 grand total = {grand_tests:,} tests", flush=True)


if __name__ == "__main__":
    main()
