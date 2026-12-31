"""Deep structural audit of LP2 unsolved pages + LP1 doublet-suppression simulation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from gematria import IDX_TO_LATIN, MOD, apply_shift_stream, atbash, first_n_primes, latin_to_indices, tokenize_runes
from score.scorer import doublet_rate, index_of_coincidence


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    unsolved = [p for p in pages if p["section"] == "LP2" and p["status"] == "UNSOLVED" and p["n_runes"] >= 50]

    lines: list[str] = ["# LP2 Deep Structural Audit (Iterasi 2)", ""]

    # 1. Cross-page lag=35 test
    lines.append("## 1. Uji Lintas-Halaman `lag=35`")
    lines.append("| Segmen | n | Matches | Rate | z-score |")
    lines.append("|---|---:|---:|---:|---:|")
    tot_m = tot_n = 0
    for p in unsolved:
        a = np.asarray(tokenize_runes(p["raw_runes"]).indices, dtype=np.int64)
        if len(a) <= 35:
            continue
        m = int(np.sum(a[:-35] == a[35:]))
        n = len(a) - 35
        tot_m += m
        tot_n += n
        exp = 1.0 / MOD
        z = (m / n - exp) / math.sqrt(exp * (1.0 - exp) / n)
        lines.append(f"| `{p['range'][:34]}` | {n} | {m} | {m/n:.4f} | {z:+.2f} |")
    z_pool = (tot_m / tot_n - 1.0 / MOD) / math.sqrt((1.0 / MOD) * (1.0 - 1.0 / MOD) / tot_n)
    lines.append(f"| **POOLED (semua)** | **{tot_n}** | **{tot_m}** | **{tot_m/tot_n:.5f}** | **{z_pool:+.2f}** |")
    lines.append("")

    # 2. Pooled lags 1..200
    lines.append("## 2. Top 10 & Bottom 5 Pooled Lags (`1..200`)")
    lag_res = []
    for lag in range(1, 201):
        ms = ns = 0
        for p in unsolved:
            a = np.asarray(tokenize_runes(p["raw_runes"]).indices, dtype=np.int64)
            if len(a) <= lag:
                continue
            ms += int(np.sum(a[:-lag] == a[lag:]))
            ns += len(a) - lag
        exp = 1.0 / MOD
        z = (ms / ns - exp) / math.sqrt(exp * (1.0 - exp) / ns)
        lag_res.append((z, lag, ms, ns, ms / ns))
    lines.append("**Tertinggi (Top 10):**")
    for z, lag, m, n, r in sorted(lag_res, reverse=True)[:10]:
        lines.append(f"- `lag={lag}`: `{m}/{n}` (`{r:.5f}`, `z={z:+.2f}`)")
    lines.append("")
    lines.append("**Terendah (Bottom 5):**")
    for z, lag, m, n, r in sorted(lag_res)[:5]:
        lines.append(f"- `lag={lag}`: `{m}/{n}` (`{r:.5f}`, `z={z:+.2f}`)")
    lines.append("")

    # 3. Interleave / stride check (2..12)
    all_u = np.concatenate([np.asarray(tokenize_runes(p["raw_runes"]).indices, dtype=np.int64) for p in unsolved])
    lines.append("## 3. Uji Interleave / Stride (`m=2..12`)")
    for m in (2, 3, 4, 5, 6, 7, 8, 12):
        rates = [round(float(np.mean(all_u[k::m][:-1] == all_u[k::m][1:])), 4) for k in range(m)]
        iocs = [round(index_of_coincidence(all_u[k::m]), 4) for k in range(m)]
        lines.append(f"- `stride={m}`: consec_match=`{rates}` | col_ioc=`{iocs}`")
    lines.append("")

    # 4. Conditional entropy & transition matrix stats on LP2
    pair = np.zeros((MOD, MOD), dtype=np.int64)
    for p in unsolved:
        a = tokenize_runes(p["raw_runes"]).indices
        for x, y in zip(a[:-1], a[1:]):
            pair[x, y] += 1
    p_xy = pair / pair.sum()
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    nz = p_xy > 0
    h_uni = float(-np.sum(p_x[p_x > 0] * np.log2(p_x[p_x > 0])))
    h_cond = float(-np.sum(p_xy[nz] * np.log2(p_xy[nz] / p_x.repeat(MOD, axis=1)[nz])))
    mi = h_uni - h_cond
    lines.append("## 4. Entropi & Mutual Information (Semua LP2 Unsolved)")
    lines.append(f"- `H(X)` unigram entropy: **`{h_uni:.5f}` bits** (max uniform mod 29 = `{math.log2(MOD):.5f}` bits)")
    lines.append(f"- `H(Y|X)` conditional entropy: **`{h_cond:.5f}` bits**")
    lines.append(f"- `I(X;Y)` mutual information: **`{mi:.5f}` bits** (hampir seluruhnya berasal dari lubang diagonal `C[i]==C[i-1]`!)")
    lines.append("")

    # 5. Doublet-suppression simulation on REAL English-GP text (LP1 solved plaintext!)
    lines.append("## 5. Simulasi: Cipher Mana yang Menghasilkan `IoC≈0.0345` & `Dbl≈0.0066`?")
    # Concatenate LP1 solved texts
    lp1_plain = []
    for p in pages:
        if p["section"] != "LP1" or p["status"] != "SOLVED":
            continue
        st = tokenize_runes(p["raw_runes"])
        if "01.jpg" in p["range"]:
            lp1_plain.extend(atbash(st.indices))
        elif "05.jpg" in p["range"] or "10.jpg-13.jpg" in p["range"] or "16.jpg" in p["range"]:
            lp1_plain.extend(st.indices)
        elif "06.jpg-09.jpg/1" in p["range"]:
            lp1_plain.extend([(28 - x - 3) % MOD for x in st.indices])
    # Extend with English corpus sample
    mb = root / "corpora" / "mabinogion_guest.txt"
    eng_raw = latin_to_indices(mb.read_text(encoding="utf-8", errors="ignore")[5000:25000])
    key_eng_raw = latin_to_indices(mb.read_text(encoding="utf-8", errors="ignore")[60000:85000])
    mlen = min(len(eng_raw), len(key_eng_raw))
    pt = np.asarray(eng_raw[:mlen], dtype=np.int64)
    rng = np.random.default_rng(7)
    key_rand = rng.integers(0, MOD, size=mlen)
    key_eng = np.asarray(key_eng_raw[:mlen], dtype=np.int64)
    primes = np.asarray([q % MOD for q in first_n_primes(len(pt) + 5)][: len(pt)], dtype=np.int64)
    phi_primes = np.asarray([(q - 1) % MOD for q in first_n_primes(len(pt) + 5)][: len(pt)], dtype=np.int64)

    sims = [
        ("Plain English-GP", pt),
        ("Vig/OTP random key (C = P + K_rand)", (pt + key_rand) % MOD),
        ("Running-key English (C = P + K_eng)", (pt + key_eng) % MOD),
        ("Prime shift (C = P + p_n mod 29)", (pt + primes) % MOD),
        ("Totient shift (C = P + (p_n-1) mod 29)", (pt + phi_primes) % MOD),
        ("Autokey CT (C[i] = P[i] + C[i-1])", None),
        ("Autokey PT (C[i] = P[i] + P[i-1])", None),
        ("Autokey PT diff (C[i] = (P[i] - P[i-1]) mod 29)", None),
        ("Sub-shift random key + skip-on-repeat (82% avoid)", None),
    ]

    def _autokey_ct(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = (arr[i] + out[i - 1]) % MOD
        return out

    def _autokey_pt(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[0] = arr[0]
        out[1:] = (arr[1:] + arr[:-1]) % MOD
        return out

    def _diff_pt(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[0] = arr[0]
        out[1:] = (arr[1:] - arr[:-1]) % MOD
        return out

    def _skip_repeat_demo(arr: np.ndarray, kr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        out[0] = (arr[0] + kr[0]) % MOD
        for i in range(1, len(arr)):
            v = (arr[i] + kr[i]) % MOD
            if v == out[i - 1] and arr[i] != 0:
                v = (v + 1) % MOD
            out[i] = v
        return out

    def _ct_no_repeat_mod28(arr: np.ndarray) -> np.ndarray:
        # C[i] = C[i-1] + 1 + (P[i] % 28) mod 29 -> NEVER repeats!
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = (out[i - 1] + 1 + (arr[i] % 28)) % MOD
        return out

    def _ct_add_p_hold_f(arr: np.ndarray) -> np.ndarray:
        # C[i] = (C[i-1] + P[i]) mod 29 -> repeats IFF P[i] == 0 (F)!
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = (out[i - 1] + arr[i]) % MOD
        return out

    def _progressive_const(arr: np.ndarray, step: int = 1) -> np.ndarray:
        idx = np.arange(len(arr), dtype=np.int64)
        return (arr + step * idx) % MOD

    sim_map = {
        "Autokey CT (C[i] = P[i] + C[i-1])": _autokey_ct(pt),
        "Autokey PT (C[i] = P[i] + P[i-1])": _autokey_pt(pt),
        "Autokey PT diff (C[i] = (P[i] - P[i-1]) mod 29)": _diff_pt(pt),
        "Sub-shift random key + skip-on-repeat (82% avoid)": _skip_repeat_demo(pt, key_rand),
    }

    lines.append("| Model Enkripsi (pada English-GP asli) | IoC | Dbl lag 1 | Dbl lag 2 |")
    lines.append("|---|---:|---:|---:|")
    for label, arr in sims:
        vec = sim_map[label] if arr is None else arr
        l1 = float(np.mean(vec[:-1] == vec[1:]))
        l2 = float(np.mean(vec[:-2] == vec[2:]))
        lines.append(f"| {label} | `{index_of_coincidence(vec):.5f}` | `{l1:.4f}` | `{l2:.4f}` |")
    for label, vec in [
        ("Running sum C[i] = (C[i-1] + P[i]) mod 29 (repeat iff F!)", _ct_add_p_hold_f(pt)),
        ("No-repeat C[i] = (C[i-1] + 1 + P[i]%28) mod 29", _ct_no_repeat_mod28(pt)),
        ("Progressive shift step=+1", _progressive_const(pt, 1)),
        ("Progressive shift step=+13", _progressive_const(pt, 13)),
        ("LP2 UNSOLVED AKTUAL (target)", all_u),
    ]:
        l1 = float(np.mean(vec[:-1] == vec[1:]))
        l2 = float(np.mean(vec[:-2] == vec[2:]))
        lines.append(f"| **{label}** | `{index_of_coincidence(vec):.5f}` | `{l1:.4f}` | `{l2:.4f}` |")

    out_path = root / "reports" / "iter2_deep_audit.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
