"""Track 4: 2D / Non-Linear / Geometric reading-order tests on Liber Primus LP2."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from gematria import MOD, tokenize_runes
from score.scorer import doublet_rate, index_of_coincidence


def grid_transform(seq: Sequence[int], width: int, order: str) -> list[int]:
    """Bijective 2D reading-order transform over rows of length `width`."""
    arr = list(seq)
    n = len(arr)
    if width < 2 or width >= n:
        return arr
    rows = [arr[i : i + width] for i in range(0, n, width)]
    R = len(rows)

    if order == "rev_all":
        return list(reversed(arr))
    if order == "rev_rows":
        return [x for row in rows for x in reversed(row)]
    if order == "boustro_h":
        out = []
        for r, row in enumerate(rows):
            out.extend(reversed(row) if r % 2 == 1 else row)
        return out
    if order == "cols_tb_lr":
        out = []
        for c in range(width):
            for r in range(R):
                if c < len(rows[r]):
                    out.append(rows[r][c])
        return out
    if order == "cols_tb_rl":
        out = []
        for c in range(width - 1, -1, -1):
            for r in range(R):
                if c < len(rows[r]):
                    out.append(rows[r][c])
        return out
    if order == "boustro_v":
        out = []
        for c in range(width):
            rr = range(R - 1, -1, -1) if c % 2 == 1 else range(R)
            for r in rr:
                if c < len(rows[r]):
                    out.append(rows[r][c])
        return out
    if order == "spiral_cw":
        # Pad conceptually with sentinel None so ragged last row stays bijective
        grid = [rows[r] + [None] * (width - len(rows[r])) for r in range(R)]
        top, bottom, left, right = 0, R - 1, 0, width - 1
        out = []
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                if grid[top][c] is not None:
                    out.append(grid[top][c])
            top += 1
            for r in range(top, bottom + 1):
                if grid[r][right] is not None:
                    out.append(grid[r][right])
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    if grid[bottom][c] is not None:
                        out.append(grid[bottom][c])
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    if grid[r][left] is not None:
                        out.append(grid[r][left])
                left += 1
        return out
    raise ValueError(f"Unknown order: {order}")


def native_line_transforms(raw_runes: str) -> dict[str, list[int]]:
    """Build reading orders using the ACTUAL page line breaks transcribed in scream314."""
    lines_idx = []
    for ln in raw_runes.splitlines():
        st = tokenize_runes(ln)
        if st.indices:
            lines_idx.append(st.indices)
    if not lines_idx:
        return {}
    max_w = max(len(l) for l in lines_idx)
    out: dict[str, list[int]] = {
        "native_fwd": [x for l in lines_idx for x in l],
        "native_rev_lines": [x for l in reversed(lines_idx) for x in l],
        "native_rev_each_line": [x for l in lines_idx for x in reversed(l)],
        "native_boustro_h": [x for i, l in enumerate(lines_idx) for x in (reversed(l) if i % 2 else l)],
        "native_cols_tb_lr": [lines_idx[r][c] for c in range(max_w) for r in range(len(lines_idx)) if c < len(lines_idx[r])],
        "native_cols_bt_lr": [lines_idx[r][c] for c in range(max_w) for r in range(len(lines_idx) - 1, -1, -1) if c < len(lines_idx[r])],
        "native_cols_tb_rl": [lines_idx[r][c] for c in range(max_w - 1, -1, -1) for r in range(len(lines_idx)) if c < len(lines_idx[r])],
    }
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    target = [p for p in pages if p["range"] == "17.jpg, 18.jpg, 19.jpg - 0.jpg-2.jpg"][0]
    raw = target["raw_runes"]
    seq = tokenize_runes(raw).indices
    n = len(seq)

    lines = [
        "# Track 4 — Analisis Pembacaan 2D & Geometri (`LP2 0.jpg–2.jpg`)",
        "",
        "> **Versi Bahasa Awam:** Di sini kita memeriksa apakah teks `LP2 0–2` seharusnya **dibaca dengan arah berbeda** (vertikal, zig-zag, spiral, terbalik/cermin, atau grid matriks lebar `W=2..30`). Pertanyaan utamanya: apakah lubang huruf kembar `0,66%` **pindah atau hilang** saat arah baca diganti?",
        "",
        f"Baseline normal (`native_fwd`, `{n}` rune): `IoC = {index_of_coincidence(seq):.5f}`, `lag1_dbl = {doublet_rate(seq):.5f}`",
        "",
        "## 1. Transformasi Berbasis Baris Asli Halaman",
        "| Urutan Baca | `lag1_dbl` | `lag2_dbl` | `diff1_ioc` | Max Col IoC (k=2..29) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, tr in native_line_transforms(raw).items():
        a = np.asarray(tr, dtype=np.int64)
        l1 = float(np.mean(a[:-1] == a[1:]))
        l2 = float(np.mean(a[:-2] == a[2:]))
        dioc = index_of_coincidence((a[1:] - a[:-1]) % MOD)
        max_col = max(
            float(np.mean([index_of_coincidence(a[c::k]) for c in range(k) if len(a[c::k]) >= 6]))
            for k in range(2, 30)
        )
        lines.append(f"| `{name}` | `{l1:.5f}` | `{l2:.5f}` | `{dioc:.5f}` | `{max_col:.5f}` |")

    lines.append("")
    lines.append("## 2. Grid Tetap (`W=2..30`) — Anomali `lag1_dbl` Terbesar / Terkecil & `diff1_ioc`")
    orders = ("rev_rows", "boustro_h", "cols_tb_lr", "cols_tb_rl", "boustro_v", "spiral_cw")
    stats = []
    for w in range(2, 31):
        for o in orders:
            tr = grid_transform(seq, w, o)
            a = np.asarray(tr, dtype=np.int64)
            l1 = float(np.mean(a[:-1] == a[1:]))
            dioc = index_of_coincidence((a[1:] - a[:-1]) % MOD)
            stats.append((l1, dioc, w, o))

    # Top 8 lowest doublet (stronger than normal 0.0055?) and top 8 highest doublet (did 0.66% move?)
    lines.append("**8 `lag1_dbl` Terendah (uji apakah efek anti-kembar *makin tajam* di arah baca tertentu!):**")
    for l1, dioc, w, o in sorted(stats, key=lambda x: x[0])[:8]:
        lines.append(f"- `W={w:2d}`, `{o}`: `lag1_dbl={l1:.5f}`, `diff1_ioc={dioc:.5f}`")
    lines.append("")
    lines.append("**8 `lag1_dbl` Tertinggi:**")
    for l1, dioc, w, o in sorted(stats, key=lambda x: -x[0])[:8]:
        lines.append(f"- `W={w:2d}`, `{o}`: `lag1_dbl={l1:.5f}`, `diff1_ioc={dioc:.5f}`")
    lines.append("")
    lines.append("**8 `diff1_ioc` Tertinggi:**")
    for l1, dioc, w, o in sorted(stats, key=lambda x: -x[1])[:8]:
        lines.append(f"- `W={w:2d}`, `{o}`: `lag1_dbl={l1:.5f}`, `diff1_ioc={dioc:.5f}`")

    out = root / "reports" / "phase4_geometry.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
