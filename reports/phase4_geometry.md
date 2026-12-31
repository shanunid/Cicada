# Track 4 — Analisis Pembacaan 2D & Geometri (`LP2 0.jpg–2.jpg`)

> **Versi Bahasa Awam:** Di sini kita memeriksa apakah teks `LP2 0–2` seharusnya **dibaca dengan arah berbeda** (vertikal, zig-zag, spiral, terbalik/cermin, atau grid matriks lebar `W=2..30`). Pertanyaan utamanya: apakah lubang huruf kembar `0,66%` **pindah atau hilang** saat arah baca diganti?

Baseline normal (`native_fwd`, `729` rune): `IoC = 0.03408`, `lag1_dbl = 0.00549`

## 1. Transformasi Berbasis Baris Asli Halaman
| Urutan Baca | `lag1_dbl` | `lag2_dbl` | `diff1_ioc` | Max Col IoC (k=2..29) |
|---|---:|---:|---:|---:|
| `native_fwd` | `0.00549` | `0.02201` | `0.03538` | `0.03615` |
| `native_rev_lines` | `0.00687` | `0.02201` | `0.03533` | `0.03623` |
| `native_rev_each_line` | `0.00687` | `0.02201` | `0.03533` | `0.03623` |
| `native_boustro_h` | `0.00687` | `0.02201` | `0.03511` | `0.03607` |
| `native_cols_tb_lr` | `0.02747` | `0.02476` | `0.03455` | `0.03742` |
| `native_cols_bt_lr` | `0.02198` | `0.03026` | `0.03427` | `0.03911` |
| `native_cols_tb_rl` | `0.02198` | `0.03026` | `0.03427` | `0.03911` |

## 2. Grid Tetap (`W=2..30`) — Anomali `lag1_dbl` Terbesar / Terkecil & `diff1_ioc`
**8 `lag1_dbl` Terendah (uji apakah efek anti-kembar *makin tajam* di arah baca tertentu!):**
- `W=19`, `rev_rows`: `lag1_dbl=0.00412`, `diff1_ioc=0.03517`
- `W=23`, `rev_rows`: `lag1_dbl=0.00412`, `diff1_ioc=0.03541`
- `W= 6`, `boustro_h`: `lag1_dbl=0.00549`, `diff1_ioc=0.03506`
- `W= 8`, `rev_rows`: `lag1_dbl=0.00549`, `diff1_ioc=0.03515`
- `W=12`, `rev_rows`: `lag1_dbl=0.00549`, `diff1_ioc=0.03508`
- `W=16`, `boustro_h`: `lag1_dbl=0.00549`, `diff1_ioc=0.03624`
- `W=18`, `rev_rows`: `lag1_dbl=0.00549`, `diff1_ioc=0.03524`
- `W=19`, `boustro_h`: `lag1_dbl=0.00549`, `diff1_ioc=0.03519`

**8 `lag1_dbl` Tertinggi:**
- `W=22`, `cols_tb_lr`: `lag1_dbl=0.04945`, `diff1_ioc=0.03470`
- `W=22`, `cols_tb_rl`: `lag1_dbl=0.04945`, `diff1_ioc=0.03469`
- `W=22`, `boustro_v`: `lag1_dbl=0.04945`, `diff1_ioc=0.03463`
- `W= 7`, `cols_tb_lr`: `lag1_dbl=0.04808`, `diff1_ioc=0.03463`
- `W= 7`, `cols_tb_rl`: `lag1_dbl=0.04808`, `diff1_ioc=0.03471`
- `W= 7`, `boustro_v`: `lag1_dbl=0.04808`, `diff1_ioc=0.03436`
- `W= 7`, `spiral_cw`: `lag1_dbl=0.04808`, `diff1_ioc=0.03438`
- `W=25`, `cols_tb_rl`: `lag1_dbl=0.04808`, `diff1_ioc=0.03480`

**8 `diff1_ioc` Tertinggi:**
- `W=16`, `boustro_h`: `lag1_dbl=0.00549`, `diff1_ioc=0.03624`
- `W=26`, `spiral_cw`: `lag1_dbl=0.00549`, `diff1_ioc=0.03593`
- `W=30`, `spiral_cw`: `lag1_dbl=0.01099`, `diff1_ioc=0.03576`
- `W= 2`, `boustro_h`: `lag1_dbl=0.01236`, `diff1_ioc=0.03575`
- `W=27`, `rev_rows`: `lag1_dbl=0.00549`, `diff1_ioc=0.03566`
- `W= 5`, `boustro_h`: `lag1_dbl=0.01099`, `diff1_ioc=0.03561`
- `W= 7`, `rev_rows`: `lag1_dbl=0.00824`, `diff1_ioc=0.03560`
- `W= 3`, `boustro_h`: `lag1_dbl=0.01236`, `diff1_ioc=0.03553`
