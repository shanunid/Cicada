"""Visual & metadata forensics across all 75 original Liber Primus JPEG scans."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _jpeg_markers(raw: bytes) -> dict[str, int]:
    counts: dict[str, int] = {}
    i = 0
    n = len(raw)
    while i < n - 1:
        if raw[i] == 0xFF and raw[i + 1] != 0xFF and raw[i + 1] != 0x00:
            m = raw[i + 1]
            name = f"FF{m:02X}"
            counts[name] = counts.get(name, 0) + 1
            if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
                i += 2
                continue
            if m == 0xDA:  # Start of scan -> stop header marker scan
                break
            if i + 3 < n:
                seg_len = (raw[i + 2] << 8) | raw[i + 3]
                i += 2 + max(2, seg_len)
                continue
        i += 1
    return counts


def analyze_page(img_path: Path) -> dict:
    raw = img_path.read_bytes()
    file_size = len(raw)
    markers = _jpeg_markers(raw)
    with Image.open(img_path) as im:
        w, h = im.size
        exif_len = len(im.info.get("exif", b""))
        comment = im.info.get("comment", b"")
        arr = np.asarray(im.convert("RGB"), dtype=np.int16)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    # Red ink detector (high R, significantly lower G/B)
    red_mask = (r > 130) & (r - g > 60) & (r - b > 60)
    dark_mask = (r < 90) & (g < 90) & (b < 90)

    red_px = int(np.sum(red_mask))
    dark_px = int(np.sum(dark_mask))

    # Connected components for red elements (distinguish drop-caps/words vs tiny dot-grid!)
    n_red_comp = 0
    tiny_red_dots = 0
    large_red_comp = 0
    red_bbox: list[int] | None = None
    if red_px > 20:
        labeled, n_red_comp = ndimage.label(red_mask)
        sizes = np.bincount(labeled.ravel())[1:]
        tiny_red_dots = int(np.sum((sizes >= 4) & (sizes <= 120)))
        large_red_comp = int(np.sum(sizes > 400))
        ys, xs = np.nonzero(red_mask)
        red_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # Symmetry check on left/right margins (first & last 22% width) for borders/crosses/spirals
    mw = int(w * 0.22)
    left_ink = float(np.mean(dark_mask[:, :mw]))
    right_ink = float(np.mean(dark_mask[:, -mw:]))
    left_right_ratio = round(left_ink / (right_ink + 1e-6), 3)

    # Check LSB parity bias on raw JPEG luminance center patch (just basic sanity check)
    cy, cx = h // 2, w // 2
    center_r = r[max(0, cy - 100) : cy + 100, max(0, cx - 100) : cx + 100]
    lsb_ones = float(np.mean(center_r & 1))

    return {
        "file": img_path.name,
        "bytes": file_size,
        "bytes_prime": _is_prime(file_size),
        "w": w,
        "h": h,
        "w_prime": _is_prime(w),
        "h_prime": _is_prime(h),
        "exif_bytes": exif_len,
        "comment_len": len(comment) if isinstance(comment, (bytes, bytearray)) else 0,
        "has_com_marker": markers.get("FFFE", 0),
        "red_px": red_px,
        "red_comps": int(n_red_comp),
        "tiny_red_dots": tiny_red_dots,
        "large_red_comps": large_red_comp,
        "red_bbox": red_bbox,
        "dark_ratio": round(dark_px / (w * h), 4),
        "left_ink": round(left_ink, 4),
        "right_ink": round(right_ink, 4),
        "lr_ratio": left_right_ratio,
        "center_lsb_ones": round(lsb_ones, 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    img_dir = root / "sources" / "scream314" / "assets" / "2014" / "liber-primus-complete"
    jpgs = sorted(img_dir.glob("*.jpg"), key=lambda p: p.name)
    results = [analyze_page(p) for p in jpgs]

    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "visual_features.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Summaries
    dims = {}
    prime_dims = 0
    with_red = []
    with_com = []
    for r in results:
        dk = f"{r['w']}x{r['h']}"
        dims[dk] = dims.get(dk, 0) + 1
        if r["w_prime"] or r["h_prime"]:
            prime_dims += 1
        if r["red_px"] > 500:
            with_red.append(r)
        if r["has_com_marker"] or r["exif_bytes"] > 0 or r["comment_len"] > 0:
            with_com.append(r)

    # Flag LP2 pages (17.jpg..74.jpg) with unusual red counts or asymmetric margins
    lp2 = [r for r in results if r["file"][:2].isdigit() and int(r["file"][:2]) >= 17]
    lines = [
        "# Forensik Visual & Metadata — 75 Halaman Asli *Liber Primus*",
        "",
        "> **Versi Bahasa Awam:** Skrip ini memindai langsung **semua 75 file gambar asli (`00.jpg`–`74.jpg`)** untuk menangkap petunjuk yang hilang di file `.txt`: tinta merah (huruf besar pembuka & *dot-grid* titik merah), komentar/EXIF tersembunyi, ukuran gambar bilangan prima, serta perbedaan motif margin kiri vs kanan antar-bab.",
        "",
        f"- Total gambar dipindai: **`{len(results)}`** | Dimensi unik: `{dims}`",
        f"- Halaman dengan lebar/tinggi bilangan prima: **`{prime_dims}`**",
        f"- Halaman dengan EXIF/COM marker: **`{len(with_com)}`** ({[x['file'] for x in with_com[:10]]})",
        f"- Halaman LP2 (`17.jpg–74.jpg`) dengan tinta merah signifikan (`>500 px`): **`{len([x for x in with_red if x in lp2])}` / `{len(lp2)}`**",
        "",
        "## Halaman LP2 dengan Tinta Merah (Penanda Awal/Akhir Bagian & Dot-Grid)",
        "| File | `red_px` | Komponen | *Tiny Red Dots* | *Large Red* | Left Ink | Right Ink | L/R Ratio | Bytes | Prima? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in lp2:
        if r["red_px"] > 500:
            lines.append(
                f"| `{r['file']}` | {r['red_px']} | {r['red_comps']} | {r['tiny_red_dots']} | "
                f"{r['large_red_comps']} | {r['left_ink']:.4f} | {r['right_ink']:.4f} | {r['lr_ratio']:.2f} | {r['bytes']} | {'Y' if r['bytes_prime'] else '-'} |"
            )

    lines.append("")
    lines.append("## Pengelompokan Motif Margin Kiri/Kanan (LP2 `17.jpg–74.jpg`)")
    lines.append("| File | `left_ink` | `right_ink` | `dark_ratio` | `center_lsb` | Bytes |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in lp2:
        lines.append(
            f"| `{r['file']}` | {r['left_ink']:.4f} | {r['right_ink']:.4f} | {r['dark_ratio']:.4f} | {r['center_lsb_ones']:.4f} | {r['bytes']} |"
        )

    out_md = reports / "visual_forensics.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[VISUAL] Scanned {len(results)} JPGs -> dims={dims} | prime_dims={prime_dims} | red_lp2={len([x for x in with_red if x in lp2])} | com/exif={len(with_com)}")
    print(f"[VISUAL] Wrote {out_md}")


if __name__ == "__main__":
    main()
