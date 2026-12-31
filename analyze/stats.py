"""Statistical profiling across Liber Primus pages (IoC, doublets, chi-square, autocorrelation)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import stats as sp_stats

from gematria import IDX_TO_LATIN, IDX_TO_RUNE, MOD, TokenStream
from score.scorer import doublet_rate, index_of_coincidence


@dataclass
class PageStats:
    page_id: str
    section: str
    status: str
    n_runes: int
    n_words: int
    mean_word_len: float
    ioc: float
    chi2_uniform: float
    chi2_p: float
    total_doublets: int
    expected_doublets: float
    doublet_rate: float
    doublet_binom_p_less: float
    intra_word_pairs: int
    intra_word_doublets: int
    intra_doublet_rate: float
    cross_word_pairs: int
    cross_word_doublets: int
    cross_doublet_rate: float
    f_count: int
    f_rate: float
    best_lag_1_60: int
    best_lag_ioc: float
    diff_ioc: float
    diff_zero_rate: float
    top_runes: str
    least_runes: str


def analyze_stream(
    page_id: str,
    section: str,
    status: str,
    stream: TokenStream,
) -> PageStats:
    idxs = np.asarray(stream.indices, dtype=np.int64)
    n = len(idxs)
    n_words = len(stream.words)
    mean_wlen = float(np.mean([len(w) for w in stream.words])) if n_words else 0.0

    counts = np.bincount(idxs, minlength=MOD)
    ioc_val = index_of_coincidence(idxs)

    expected_freq = n / MOD if n else 1.0
    chi2_stat, chi2_p = (
        sp_stats.chisquare(counts, f_exp=np.full(MOD, expected_freq))
        if n >= MOD
        else (0.0, 1.0)
    )

    n_pairs = max(0, n - 1)
    total_dbl = int(np.sum(idxs[:-1] == idxs[1:])) if n_pairs else 0
    exp_dbl = n_pairs / MOD
    dbl_rate = total_dbl / n_pairs if n_pairs else 0.0
    binom_p = (
        float(sp_stats.binom.cdf(total_dbl, n_pairs, 1.0 / MOD))
        if n_pairs
        else 1.0
    )

    # Split doublets into intra-word vs cross-word-boundary!
    intra_pairs = 0
    intra_dbl = 0
    for w in stream.words:
        if len(w) >= 2:
            intra_pairs += len(w) - 1
            for a, b in zip(w[:-1], w[1:]):
                if a == b:
                    intra_dbl += 1
    cross_pairs = n_pairs - intra_pairs
    cross_dbl = total_dbl - intra_dbl

    f_count = int(counts[0])
    f_rate = f_count / n if n else 0.0

    # Best periodic key-length IoC (lags 1..60)
    best_lag = 1
    best_lag_ioc = 0.0
    for k in range(1, min(61, max(2, n // 4))):
        col_iocs = [index_of_coincidence(idxs[c::k]) for c in range(k) if len(idxs[c::k]) >= 4]
        if col_iocs:
            avg_ioc = float(np.mean(col_iocs))
            if avg_ioc > best_lag_ioc:
                best_lag_ioc = avg_ioc
                best_lag = k

    # First-difference stream D[i] = (C[i] - C[i-1]) mod 29
    if n >= 3:
        diff = (idxs[1:] - idxs[:-1]) % MOD
        diff_ioc = index_of_coincidence(diff)
        diff_zero = float(np.mean(diff == 0))
    else:
        diff_ioc = 0.0
        diff_zero = 0.0

    order = np.argsort(-counts)
    top_runes = " ".join(f"{IDX_TO_LATIN[i]}({counts[i]})" for i in order[:5])
    least_runes = " ".join(f"{IDX_TO_LATIN[i]}({counts[i]})" for i in order[-5:])

    return PageStats(
        page_id=page_id,
        section=section,
        status=status,
        n_runes=n,
        n_words=n_words,
        mean_word_len=round(mean_wlen, 3),
        ioc=round(ioc_val, 5),
        chi2_uniform=round(float(chi2_stat), 2),
        chi2_p=float(chi2_p),
        total_doublets=total_dbl,
        expected_doublets=round(exp_dbl, 2),
        doublet_rate=round(dbl_rate, 5),
        doublet_binom_p_less=float(binom_p),
        intra_word_pairs=intra_pairs,
        intra_word_doublets=intra_dbl,
        intra_doublet_rate=round(intra_dbl / intra_pairs if intra_pairs else 0.0, 5),
        cross_word_pairs=cross_pairs,
        cross_word_doublets=cross_dbl,
        cross_doublet_rate=round(cross_dbl / cross_pairs if cross_pairs else 0.0, 5),
        f_count=f_count,
        f_rate=round(f_rate, 5),
        best_lag_1_60=best_lag,
        best_lag_ioc=round(best_lag_ioc, 5),
        diff_ioc=round(diff_ioc, 5),
        diff_zero_rate=round(diff_zero, 5),
        top_runes=top_runes,
        least_runes=least_runes,
    )


def autocorrelation_table(idxs: Sequence[int], max_lag: int = 200) -> list[dict[str, float]]:
    arr = np.asarray(idxs, dtype=np.int64) % MOD
    n = len(arr)
    out = []
    for lag in range(1, min(max_lag, n - 1) + 1):
        matches = int(np.sum(arr[:-lag] == arr[lag:]))
        total = n - lag
        rate = matches / total
        expected = 1.0 / MOD
        se = math.sqrt(expected * (1.0 - expected) / total)
        z = (rate - expected) / (se + 1e-12)
        out.append({"lag": lag, "matches": matches, "total": total, "rate": round(rate, 5), "z": round(z, 3)})
    return out


def write_stats_report(stats_list: list[PageStats], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stats_summary.json"
    md_path = out_dir / "stats_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in stats_list], f, indent=2)

    lines = [
        "# Liber Primus Statistical Profile",
        "",
        f"Random uniform mod 29 expected IoC = `{1/MOD:.5f}` | expected doublet rate = `{1/MOD:.5f}`",
        "",
        "| Page | Sec | Status | Runes | Words | IoC | Chi2 p | Dbl (Obs/Exp) | Dbl p(≤) | Intra Dbl | Cross Dbl | Best Lag | Lag IoC | Top Runes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in stats_list:
        lines.append(
            f"| `{s.page_id}` | {s.section} | {s.status} | {s.n_runes} | {s.n_words} | "
            f"{s.ioc:.5f} | {s.chi2_p:.2e} | {s.total_doublets}/{s.expected_doublets:.1f} | "
            f"{s.doublet_binom_p_less:.2e} | {s.intra_word_doublets}/{s.intra_word_pairs} ({s.intra_doublet_rate:.3f}) | "
            f"{s.cross_word_doublets}/{s.cross_word_pairs} ({s.cross_doublet_rate:.3f}) | "
            f"{s.best_lag_1_60} | {s.best_lag_ioc:.4f} | {s.top_runes} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
