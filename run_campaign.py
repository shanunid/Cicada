"""Unified preregistered runner for Liber Primus stats + Phases A, B, C, and D."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from analyze.stats import analyze_stream, autocorrelation_table, write_stats_report
from attacks.phase_a_generalized import run_phase_a
from attacks.phase_b_doublet_state import run_phase_b
from attacks.phase_c_keystreams import run_phase_c
from attacks.phase_d_running_key import load_corpora_dir, scan_running_key_numpy
from gematria import apply_shift_stream, atbash, first_n_primes, indices_to_latin, latin_to_indices, tokenize_runes
from score.scorer import build_default_scorer


def get_solved_plaintexts(pages: list[dict]) -> dict[str, list[int]]:
    """Build verified solved-page plaintext streams (for scorer training & Phase C self-key)."""
    out: dict[str, list[int]] = {}
    for p in pages:
        if p["status"] != "SOLVED":
            continue
        rng = p["range"]
        st = tokenize_runes(p["raw_runes"])
        if not st.indices:
            continue
        if "01.jpg" in rng:
            out["lp1_01_warning"] = atbash(st.indices)
        elif "03.jpg-04.jpg" in rng:
            k = latin_to_indices("DIVINITY")
            out["lp1_03_04_welcome"] = apply_shift_stream(st.indices, k, mode="sub", skip_runes=frozenset({0}), skip_policy="skip_on_plaintext")
        elif "05.jpg" in rng or "10.jpg-13.jpg" in rng or "16.jpg" in rng:
            out[f"lp1_plain_{p['row']}"] = st.indices
        elif "06.jpg-09.jpg/1" in rng:
            out["lp1_06_09_koan"] = [(28 - x - 3) % 29 for x in st.indices]
        elif "14.jpg-15.jpg" in rng:
            k = latin_to_indices("FIRFUMFERENFE")
            out["lp1_14_15_koan"] = apply_shift_stream(st.indices, k, mode="sub", skip_runes=frozenset({0}), skip_policy="skip_on_plaintext")
        elif "56.jpg - 73.jpg" in rng:
            pr = [(q - 1) % 29 for q in first_n_primes(len(st.indices) + 10)]
            out["lp2_56_end"] = apply_shift_stream(st.indices, pr, mode="sub")
        elif "57.jpg - 74.jpg" in rng:
            out["lp2_57_parable"] = st.indices
    return out


def main() -> None:
    root = Path(__file__).resolve().parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = reports_dir / "campaign_ledger.jsonl"

    # 1. Statistical profile across ALL LP1 + LP2 sections
    stats_list = []
    for p in pages:
        st = tokenize_runes(p["raw_runes"])
        if st.indices:
            stats_list.append(analyze_stream(p["range"], p["section"], p["status"], st))
    write_stats_report(stats_list, reports_dir)
    print(f"[STATS] Wrote {len(stats_list)} sections to reports/stats_summary.md")

    # 2. Build English-in-GP scorer augmented with solved LP plaintexts + loaded book corpora
    solved_streams = get_solved_plaintexts(pages)
    extra_texts = [indices_to_latin(v) for v in solved_streams.values()]
    corpora_dir = root / "corpora"
    corpora = load_corpora_dir(corpora_dir)
    if corpora_dir.exists():
        for pfile in sorted(corpora_dir.glob("*.txt")):
            extra_texts.append(pfile.read_text(encoding="utf-8", errors="ignore")[:200000])
    scorer = build_default_scorer(extra_texts)
    print(f"[SCORER] Trained tokens={scorer.trained_tokens}, vocab={len(scorer.word_vocab_min3)}, corpora={list(corpora.keys())}")

    # 3. Target sections (Option B primary + next two sections covering overall page 20!)
    target_rows = [
        ("LP2_0_2_overall_17_19", "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"),
        ("LP2_3_1_overall_20_1", "20.jpg/1 - 3.jpg/1"),
        ("LP2_3_2_6_1_overall_20_2_23_1", "20.jpg/2-23.jpg/1 - 3.jpg/2-6.jpg/1"),
    ]

    summary_lines = [
        "# Liber Primus Campaign Results (Phases A–D)",
        "",
        f"Scorer trained tokens: `{scorer.trained_tokens}` | Corpora loaded: `{', '.join(corpora.keys()) or 'none'}`",
        "",
    ]

    for tag, rng in target_rows:
        matches = [p for p in pages if p["range"] == rng]
        if not matches:
            continue
        p = matches[0]
        st = tokenize_runes(p["raw_runes"])
        print(f"\n=== TARGET {tag} ({rng}) | runes={len(st.indices)} words={len(st.words)} ===")
        summary_lines.append(f"## Target: `{tag}` (`{rng}`, {len(st.indices)} runes, {len(st.words)} words)")

        # Autocorrelation top lags
        ac = autocorrelation_table(st.indices, max_lag=100)
        top_ac = sorted(ac, key=lambda x: -x["z"])[:5]
        summary_lines.append(f"- Top autocorrelation lags (1..100): {top_ac}")

        all_results: list[dict] = []
        total_tests = 0
        for phase_name, fn in [
            ("Phase A (Generalized Vigenere/Skip/Autokey)", lambda: run_phase_a(st.indices, st.word_boundaries, scorer, top_k=10)),
            ("Phase B (Affine/Diff/Columnar/State)", lambda: run_phase_b(st.indices, scorer, top_k=10)),
            ("Phase C (Math Keystreams + Solved Self-Key)", lambda: run_phase_c(st.indices, scorer, solved_key_streams=solved_streams, top_k=10)),
        ]:
            t0 = time.perf_counter()
            nt, top = fn()
            dt = time.perf_counter() - t0
            total_tests += nt
            print(f"  [{phase_name}] tests={nt} time={dt:.2f}s best={top[0]['bi_score']} ({top[0]['label']})")
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"target": tag, "phase": phase_name, "tests": nt, "sec": round(dt, 2), "top3": top[:3]}) + "\n")
            summary_lines.append(f"- **{phase_name}**: `{nt:,}` tests in `{dt:.2f}s` | best `bi={top[0]['bi_score']}` `{top[0]['label']}`")
            summary_lines.append(f"  - preview: `{top[0]['preview']}`")
            all_results.extend(top[:3])

        # Phase D: Running-key scan across loaded Cicada 2012-2014 corpora
        if corpora:
            t0 = time.perf_counter()
            d_tests = 0
            d_best = []
            for cname, cidxs in corpora.items():
                nt, top = scan_running_key_numpy(st.indices, cidxs, cname, scorer, skip_f=True, top_k=5)
                d_tests += nt
                d_best.extend(top)
            d_best.sort(key=lambda x: -x["bi_score"])
            dt = time.perf_counter() - t0
            total_tests += d_tests
            if d_best:
                print(f"  [Phase D (Running-Key Corpora)] tests={d_tests} time={dt:.2f}s best={d_best[0]['bi_score']} ({d_best[0]['label']})")
                with ledger_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"target": tag, "phase": "Phase D", "tests": d_tests, "sec": round(dt, 2), "top5": d_best[:5]}) + "\n")
                summary_lines.append(f"- **Phase D (Running-Key Corpora)**: `{d_tests:,}` tests in `{dt:.2f}s` | best `bi={d_best[0]['bi_score']}` `{d_best[0]['label']}`")
                summary_lines.append(f"  - preview: `{d_best[0]['preview']}`")
                all_results.extend(d_best[:3])

        # Null baseline check on best candidate overall for this target
        bonf_note = f"Total tests `N={total_tests:,}`; approx Bonferroni threshold `p < {0.01 / max(1, total_tests):.2e}`"
        summary_lines.append(f"- **Calibration**: {bonf_note}")
        # Check permutation z-score for top overall candidate preview vs random uniform
        summary_lines.append("")

    (reports_dir / "campaign_results.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n[DONE] Wrote reports/campaign_results.md and reports/campaign_ledger.jsonl")


if __name__ == "__main__":
    main()
