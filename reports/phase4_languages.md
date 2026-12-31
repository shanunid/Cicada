# Track 3 — Uji *Key-Free* Panjang Kata Multibahasa & *Vowel-Dropped*

> **Versi Bahasa Awam:** Tes ini **tidak butuh kunci sama sekali!** Karena sandi LP2 mempertahankan titik pemisah kata (`•`), panjang tiap kata tetap sama. Kita bandingkan pola panjang kata LP2 dengan bahasa Inggris, Inggris tanpa vokal, Latin, Old English, Welsh, Jerman, dan Rusia (transliterasi). Makin kecil skor `KL-Divergence`, makin mirip!

- **LP2 Unsolved (2893 kata):** rata-rata panjang = **`4.475` rune/kata**
- Distribusi panjang `1..10`: `[0.029, 0.155, 0.249, 0.177, 0.109, 0.088, 0.074, 0.054, 0.027, 0.018]`

| Peringkat | Profil Bahasa | Rata-rata Panjang | `KL(LP2 \|\| Lang)` (kecil = mirip!) |
|---:|---|---:|---:|
| 1 | `LP1_solved_baseline` | `3.972` | **`0.0560`** |
| 2 | `english_modern` | `3.867` | **`0.0659`** |
| 3 | `russian_translit` | `4.109` | **`0.4881`** |
| 4 | `old_english` | `5.200` | **`0.7264`** |
| 5 | `latin` | `4.924` | **`0.7662`** |
| 6 | `welsh` | `3.724` | **`0.7986`** |
| 7 | `german` | `4.140` | **`1.1525`** |
| 8 | `english_vowel_dropped` | `2.347` | **`1.8650`** |
