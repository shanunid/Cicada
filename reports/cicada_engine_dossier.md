# Dossier Sejarah & Rekayasa Balik *Engine* LP2 (Cicada 3301, 2012–2026)

> **Versi Bahasa Awam:** Dokumen ini merangkum **semua petunjuk asli** Cicada 3301 (hanya yang ditandatangani kunci PGP resmi `7A35090F`) dan menjelaskan **kenapa** metode pemecahan bagian awal buku (**LP1**) gagal di bagian utama (**LP2**). Intinya: LP2 punya "sidik jari" unik (huruf kembar bersebelahan ditekan ke **`0,66%`**), jadi kita harus meneliti **jenis mesin sandinya**, bukan cuma mengganti-ganti kata kunci biasa.

---

## 1. Linimasa Primer Terverifikasi (Kunci PGP `7A35090F`)
Semua klaim di bawah bersumber langsung dari arsip lokal `sources/scream314/` dan `sources/rtkd_iddqd/`:

| Tanggal | Tonggak Utama | Buku / Mekanisme Terpakai |
|---|---|---|
| **Jan 2012** | Puzzle #1 (`1CcV1.jpg` → OutGuess → `r/a2e7j6ic78h0j`) | Caesar +4, *OutGuess*, ***The Mabinogion*** (Charlotte Guest — anagram `CageThrottleUs`/`ImagoOnNib`), ***Agrippa*** (William Gibson), ***The Lady of Shalott*** (Tennyson), ***The Marriage of Heaven and Hell*** (William Blake), MIDI substitution. |
| **Jan 2013** | Puzzle #2 (Linux ISO `3301`, `761.mp3`, Gematria Primus 2013) | ***Liber AL vel Legis*** (*Book of the Law*, Aleister Crowley), *missing primes* (`73..1223`), cookies `167` & `761`, file `/tmp/wisdom` & `/tmp/folly`, audio *The Instar Emergence*. |
| **Jan 2014** | Puzzle #3 (`zN4h51m.jpg` → `auqgnxjtvdbll3pv.onion` → *Liber Primus*) | ***Self-Reliance*** (Ralph Waldo Emerson), *Liber Primus* (75 halaman = **LP1**: 17 halaman terpecahkan; **LP2**: 58 halaman, hanya `56.jpg` & `57.jpg` terpecahkan!). |
| **Jan 2016** | Pesan PGP `4gq25.jpg` (1 Jan 2016, key `7A35090F`) | `"Liber Primus is the way. Its words are the map, their meaning is the road, and their numbers are the direction."` |
| **Apr 2017** | Pesan PGP terakhir terverifikasi (`pastebin.com/yEiTHhvF`, 4 Apr 2017) | Peringatan: `"Beware false paths. Always verify PGP signature from 7A35090F."` |
| **2018–Des 2026** | **Nihil pesan PGP baru.** Seluruh klaim pesan 2025–2026 tanpa tanda tangan `7A35090F` dianggap hoaks/ARG tiruan. | Upaya otomatis besar (termasuk *riskaversetechnology*, **1,24 miliar** tes dekoder, dibekukan Nov 2026) menghasilkan *null result*. Riset komunitas 2025–2026 bergeser ke **OTP-class / *rejection-loop* / *skip-aware beam-search***. |

---

## 2. Perbandingan *Engine* LP1 (Terpecahkan) vs LP2 (Buntu)

| Properti | LP1 (`00–16.jpg`) | LP2 `56.jpg` & `57.jpg` | LP2 `0–55.jpg` (**Unsolved**, `12.933` pasang) |
|---|---|---|---|
| **IoC** | `0.0390 – 0.0672` | `0.0341` (`56`), `0.0641` (`57`) | **`0.0341 – 0.0346`** (tepat rata `1/29`) |
| **Chi² Uniform `p`** | `< 10⁻⁴` (sangat miring) | `0.51` (`56`), `10⁻¹¹` (`57`) | **`0.08 – 0.99`** (sepenuhnya rata) |
| **Doublet `lag 1`** | `1.9% – 4.5%` | `2.4%` (`56`), `1.1%` (`57`) | **`0.665%`** (`z = -17.35`!) |
| **Doublet `lag 2..200`** | Normal / pola kata | Normal | **`3.40% – 3.41%`** (tepat acak `1/29`) |
| **Batas kata/baris** | Tidak menekan doublet | — | Intra `0.63%`, antar-kata `0.80%`, antar-baris `0.63%` |
| **Cipher dikenal** | Atbash, Caesar `−3`, Vigenère (`DIVINITY`, `FIRFUMFERENFE`) + *F-skip* | `phi(prime)` (`56`), plaintext (`57`) | **Belum diketahui** |

---

## 3. Katalog Hipotesis *Engine* LP2 (Prioritas Fase 3)

| Kelas Engine | Bisa Hasilkan `IoC≈0.0345`? | Bisa Hasilkan `lag1≈0.665%` & `lag2≈3.41%`? | Status |
|---|---|---|---|
| Vigenère / Caesar / Running-key polos | Hanya bila kunci panjang | **TIDAK** (`lag1 ≈ 3.0–3.6%`) | Gugur (Iter 1–2) |
| Prime / Totient `phi(p)` polos | Ya (`0.0345`) | **TIDAK** (`lag1 ≈ 3.0%`) | Gugur (Iter 1–2) |
| **Rejection-Loop / *Soft No-Repeat*** (`while c == c_prev: skip key`) | **YA** | **YA** (`0%` s.d. `~1%` tergantung aturan pengecualian!) | **Uji Utama Fase 3** |
| **Skip-Aware Running Key** (dinamis `key-skip` + `key-hold`) | Ya | Ya (bila disertai filter) | **Uji Utama Fase 3 (*Beam Decoder*)** |
| **PRNG (`LCG`, `xorshift32`, `MT19937`) + Rejection** | **YA** | **YA** | **Uji Utama Fase 3** |
| **Chaocipher (mod 29, 2 disk berputar)** | **YA** | Bergantung dinamika disk | **Uji Fase 3** |
| **Hill Cipher `2×2` mod 29** | Ya | Biasanya `~3.45%` (uji *crib-drag* cepat!) | **Uji Fase 3** |
| **Word-Sum / *Numbers Are the Direction*** (LP1/LP2 word-sums) | Ya | Uji variasi *skip-on-repeat* | **Uji Fase 3** |

---

## 4. Kurasi Buku Lawas & Referensi Tambahan
Sudah terverifikasi & diuji (12 buku di `corpora/`): *The Mabinogion*, *Marriage of Heaven and Hell*, *Songs of Innocence & Experience*, *Emerson Essays/Self-Reliance*, *Tennyson Poems*, *Liber AL vel Legis*, *Gospel of Thomas*, *Epic of Gilgamesh*, *Egyptian Book of the Dead*, *Diamond Sutra*, *Tao Te Ching*, *KJV Bible (Genesis)*.

Tambahan Fase 3 (domain publik / arsip terbuka terverifikasi): *Corpus Hermeticum* / *Emerald Tablet*, *The Kybalion*, *Bhagavad Gita*, *I Ching*, *Book of Enoch*, *The Upanishads*, *OutGuess* resmi 2012–2016 + *plaintext* LP1. *(Buku berhak cipta seperti William Gibson's `Agrippa` hanya bisa dipindai bila user menyediakan salinan legal lokal.)*
