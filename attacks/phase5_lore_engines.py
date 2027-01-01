"""Phase 5: Lore-derived keystreams (1231507051321, Parable, 2013 cookies, SHA-256/512 counter chains, q-sweep)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np

from attacks.phase3_engines import LCG_SPECS, gen_lcg, gen_xorshift32
from attacks.phase4_collision_retry import viterbi_decode_collision_retry
from gematria import MOD, first_n_primes, indices_to_latin, latin_to_indices, tokenize_runes
from score.scorer import GPScorer, build_default_scorer

# Verified Cicada lore constants (2012-2016)
PALINDROMIC_PRIME = 1231507051321
LORE_SEEDS: dict[str, int] = {
    "1231507051321": PALINDROMIC_PRIME,
    "1231507051321_u32": PALINDROMIC_PRIME & 0xFFFFFFFF,
    "1231507051321_m31": PALINDROMIC_PRIME % ((1 << 31) - 1),
    "parable_1595277641": 1595277641,
    "parable_line1_1259": 1259,
    "instar_761": 761,
    "instar_dur_167": 167,
    "cicada_3301": 3301,
    "cicada_1033": 1033,
    "pgp_845145127": 845145127,
    "img_2012_prod": 509 * 503 * 3301,
    "img_2012_509_502": 509 * 502 * 3301,
    "pgp_key_7A35090F": 0x7A35090F,
    "sum_digits_31": 31,
    "digits_13": 13,
}

HASH_SEEDS: list[str] = [
    "1231507051321",
    "c1231507051321@gmail.com",
    "3301",
    "1033",
    "761",
    "167",
    "1595277641",
    "1259",
    "PARABLE",
    "INTUS",
    "DIVINITY",
    "INSTAR",
    "LIBER PRIMUS",
    "LIBERPRIMUS",
    "THE INSTAR EMERGENCE",
    "7A35090F",
    # Official 2013 cookies from hints_never_used.md
    "6941f707ff39d259ff71657a79cb6b54c184d2f0455810109c1a960860bde0e6",
    "7bc1e7805ccfa518920f0d94fc4e8f7dbd83287a03b337b89109cd2287befae5",
]


def gen_hash_counter_stream(seed_str: str, algo: str, length: int, fmt: str = "colon") -> list[int]:
    """Generate mod-29 stream from H(seed || counter) byte digests."""
    hfn = hashlib.sha256 if algo == "sha256" else hashlib.sha512
    out: list[int] = []
    ctr = 0
    while len(out) < length:
        if fmt == "colon":
            msg = f"{seed_str}:{ctr}".encode("utf-8")
        elif fmt == "plain":
            msg = f"{seed_str}{ctr}".encode("utf-8")
        else:
            msg = seed_str.encode("utf-8") + ctr.to_bytes(4, "big")
        digest = hfn(msg).digest()
        for b in digest:
            out.append(b % MOD)
            if len(out) >= length:
                break
        ctr += 1
    return out


def gen_mt19937_stream(seed: int, length: int) -> list[int]:
    r = random.Random(seed)
    return [r.randrange(MOD) for _ in range(length)]


def build_lore_streams(length: int) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    # 1. Digit streams of 1231507051321
    d13 = [int(ch) for ch in str(PALINDROMIC_PRIME)]
    out["digits_1231507051321"] = d13
    out["digits_1231507051321_rev"] = list(reversed(d13))
    cum = []
    s = 0
    for _ in range(length):
        s = (s + d13[len(cum) % len(d13)]) % MOD
        cum.append(s)
    out["digits_1231507051321_cum"] = cum

    # 2. MT19937 + LCG + xorshift32 for all lore constants
    for name, sd in LORE_SEEDS.items():
        out[f"mt19937:{name}"] = gen_mt19937_stream(sd, length)
        out[f"glibc:{name}"] = gen_lcg("glibc", sd, length).tolist()
        out[f"xorshift32:{name}"] = gen_xorshift32(sd, length).tolist()
        out[f"msvc:{name}"] = gen_lcg("msvc", sd, length).tolist()

    # 3. SHA-256 & SHA-512 hash-counter chains
    for hs in HASH_SEEDS:
        tag = hs[:16].replace(" ", "_").replace("@", "_")
        for algo in ("sha256", "sha512"):
            for fmt in ("colon", "plain"):
                out[f"{algo}_{fmt}:{tag}"] = gen_hash_counter_stream(hs, algo, length, fmt=fmt)

    return out


def _eval_stream(
    ct_short: list[int],
    ct_full: list[int],
    sname: str,
    stream: list[int],
    scorer: GPScorer,
    null_max_by_lit: dict[bool, float],
    q: float = 0.80,
) -> tuple[int, list[dict]]:
    nt = 0
    hits: list[dict] = []
    m = len(stream)
    k_long = [stream[i % m] for i in range(len(ct_full) * 2 + 40)]
    k_short = k_long[: len(ct_short) * 2 + 20]

    for lit_f in (False, True):
        for mode in ("sub", "add"):
            # Rigid 1:1 check first
            sign = -1 if mode == "sub" else 1
            rigid_pt = [(c + sign * stream[i % m]) % MOD for i, c in enumerate(ct_short)]
            r_sc = round(float(scorer.score_bigram(rigid_pt)), 4)
            nt += 1
            hits.append({
                "stream": sname, "decoder": "rigid", "mode": mode, "lit_f": lit_f, "q": 0.0,
                "score": r_sc, "oos_score": None, "oos_pass": False,
                "preview": indices_to_latin(rigid_pt[:80]),
            })
            # Collision-retry Viterbi check
            res = viterbi_decode_collision_retry(ct_short, k_short, scorer, mode=mode, q=q, literal_f=lit_f, beam=16)
            nt += 1
            cand = {
                "stream": sname, "decoder": "viterbi", "mode": mode, "lit_f": lit_f, "q": q,
                "score": res["norm_score"], "retries": res["retries"], "oos_score": None, "oos_pass": False,
                "preview": res["preview"],
            }
            if res["norm_score"] > null_max_by_lit[lit_f] + 0.25:
                oos = viterbi_decode_collision_retry(ct_full, k_long, scorer, mode=mode, q=q, literal_f=lit_f, beam=24)
                cand["oos_score"] = oos["norm_score"]
                cand["oos_pass"] = oos["norm_score"] > -3.10
                cand["oos_preview"] = oos["preview"]
            hits.append(cand)
    hits.sort(key=lambda x: -x["score"])
    return nt, hits[:4]


def _worker(args: tuple) -> tuple[int, list[dict]]:
    ct_short, ct_full, items, extra_texts, null_max_by_lit, q = args
    sc = build_default_scorer(extra_texts)
    tot = 0
    best: list[dict] = []
    for sname, svals in items:
        nt, top = _eval_stream(ct_short, ct_full, sname, svals, sc, null_max_by_lit, q=q)
        tot += nt
        best.extend(top)
    best.sort(key=lambda x: -x["score"])
    return tot, best[:6]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 1)

    root = Path(__file__).resolve().parent.parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    extra_texts = []
    for fn in ("mabinogion_guest.txt", "emerson_essays_first.txt", "blake_marriage_heaven_hell.txt"):
        p = root / "corpora" / fn
        if p.exists():
            extra_texts.append(p.read_text(encoding="utf-8", errors="ignore")[:80000])
    scorer = build_default_scorer(extra_texts)

    # Build lore streams
    streams = build_lore_streams(1800)
    stream_items = list(streams.items())
    print(f"[PHASE 5] workers={workers} | lore_streams={len(stream_items)}", flush=True)

    targets = [
        ("LP2_0_2_overall_17_19", "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"),
        ("LP2_3_1_overall_20_1", "20.jpg/1 - 3.jpg/1"),
        ("LP2_3_2_6_1_overall_20_2_23_1", "20.jpg/2-23.jpg/1 - 3.jpg/2-6.jpg/1"),
    ]

    md = [
        "# Fase 5 — Petunjuk *Lore* `1231507051321`, *Hash-Chain*, & `q`-Sweep",
        "",
        "> **Versi Bahasa Awam:** Kita menguji langsung **semua angka & hash ikonik Cicada** (`1231507051321` prima palindrom 13 digit, `1595277641` *Parable*, `761`/`167` *Instar*, `3301`/`1033`, dan 2 *cookie* resmi 2013) sebagai *seed* generator acak dan *hash chain* SHA-256/512 — **termasuk di bawah aturan *collision-retry* (`q=0,80`)** dan **gate verifikasi *out-of-sample* penuh** supaya nol *false positive*!",
        "",
        f"- Compute: `{workers}` CPU worker(s) | Total *lore streams*: `{len(stream_items)}`",
        "",
    ]

    all_out = []
    grand_tests = 0
    for tag, rng in targets:
        p = [x for x in pages if x["range"] == rng][0]
        ct_full = tokenize_runes(p["raw_runes"]).indices
        ct_short = ct_full[: min(len(ct_full), 120)]

        # Calibrate SEPARATE null_max for litF=False and litF=True (60 trials each!)
        rng_np = np.random.default_rng(1231)
        null_by_lit: dict[bool, float] = {}
        null_stats: dict[str, dict] = {}
        for lf in (False, True):
            vals = [
                viterbi_decode_collision_retry(
                    ct_short, rng_np.integers(0, MOD, size=len(ct_short) * 2 + 20).tolist(),
                    scorer, q=0.80, literal_f=lf, beam=16,
                )["norm_score"]
                for _ in range(60)
            ]
            null_by_lit[lf] = float(max(vals))
            null_stats[f"litF={lf}"] = {"mean": round(float(np.mean(vals)), 4), "max": round(float(max(vals)), 4)}

        print(f"\n=== TARGET {tag} | null={null_stats} ===", flush=True)
        md.append(f"## Target: `{tag}` (`{rng}`, {len(ct_full)} rune)")
        md.append(f"- Kalibrasi terpisah (60 uji acak/mode): `litF=False` max=`{null_stats['litF=False']['max']}` | `litF=True` max=`{null_stats['litF=True']['max']}`")

        t0 = time.perf_counter()
        chunks = [stream_items[i::workers] for i in range(workers)]
        nt_sum = 0
        best: list[dict] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for nt, top in ex.map(_worker, [(ct_short, ct_full, ch, extra_texts, null_by_lit, 0.80) for ch in chunks]):
                nt_sum += nt
                best.extend(top)
        best.sort(key=lambda x: -x["score"])
        dt = time.perf_counter() - t0
        grand_tests += nt_sum
        top = best[0]
        oos_hits = [x for x in best if x.get("oos_pass")]
        print(f"  [Lore] tests={nt_sum:,} time={dt:.1f}s best={top['score']} ({top['stream']} {top['decoder']} {top['mode']} litF={top['lit_f']} oos={top['oos_score']} pass={top['oos_pass']})", flush=True)
        md.append(f"- Total tes: `{nt_sum:,}` (`{dt:.1f}s`) | **`OOS_PASS` hits: `{len(oos_hits)}`**")
        for b in best[:3]:
            md.append(f"  - `{b['score']}` | `{b['stream']}` `{b['decoder']}` `{b['mode']}` `litF={b['lit_f']}` `oos={b['oos_score']}` (`pass={b['oos_pass']}`) → `{b['preview']}`")
        md.append("")
        all_out.append({"target": tag, "null": null_stats, "tests": nt_sum, "oos_hits": oos_hits, "top5": best[:5]})

    # q-sensitivity sweep on LP2_0_2 (offsets 0..50 for primes & totient across q=0.70,0.75,0.80,0.85)
    p0 = [x for x in pages if x["range"] == "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"][0]
    ct0_full = tokenize_runes(p0["raw_runes"]).indices
    ct0 = ct0_full[:120]
    pr = first_n_primes(400)
    q_streams = {"primes": [q % MOD for q in pr], "totient": [(q - 1) % MOD for q in pr]}
    q_lines = []
    for qval in (0.70, 0.75, 0.80, 0.85):
        best_q = None
        for sn, sv in q_streams.items():
            for off in range(40):
                ks = sv[off : off + 280]
                for mode in ("sub", "add"):
                    res = viterbi_decode_collision_retry(ct0, ks, scorer, mode=mode, q=qval, literal_f=False, beam=16)
                    grand_tests += 1
                    if best_q is None or res["norm_score"] > best_q["score"]:
                        best_q = {"q": qval, "stream": sn, "off": off, "mode": mode, "score": res["norm_score"], "retries": res["retries"], "preview": res["preview"]}
        q_lines.append(best_q)
    md.append("## `q`-Sensitivity Sweep (`LP2 0.jpg–2.jpg`, offsets `0..39`, `litF=False`)")
    for ql in q_lines:
        md.append(f"- `q={ql['q']:.2f}`: best `{ql['score']}` (`{ql['stream']}` `off={ql['off']}` `{ql['mode']}` `r={ql['retries']}`) → `{ql['preview']}`")
    md.append(f"\n**Grand Total Fase 5:** `{grand_tests:,}` pengujian.")

    (reports / "phase5_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (reports / "phase5_ledger.json").write_text(json.dumps({"results": all_out, "q_sweep": q_lines, "total_tests": grand_tests}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 5 grand total = {grand_tests:,}", flush=True)


if __name__ == "__main__":
    main()
