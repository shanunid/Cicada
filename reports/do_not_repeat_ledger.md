# Ledger Anti-Duplikasi — Sinkronisasi `open-liber-primus` (2026)

> **Versi Bahasa Awam:** Daftar ini disusun dari **`1.037` catatan riset komunitas `open-liber-primus`** agar kita **berhenti membuang tenaga** pada metode yang sudah terbukti gagal, dan memfokuskan 100% kekuatan komputasi kita ke celah yang **benar-benar masih terbuka** (terutama aturan **`collision-retry` ~80%**!).

## 1. SUDAH GUGUR / Dieliminasi (*DO NOT REPEAT*)
- **Repeating keys tanpa *collision-retry*** (Vigenère, Beaufort, Quagmire 1–20, pendek 4–13 rune **bahkan dengan** *retry* tetap gagal karena frekuensi huruf tetap miring!).
- **Number streams tanpa *collision-retry*** (`primes`, `totient`, Fibonacci, dll. pada offset `0..10.000`, dengan atau tanpa *F-skip*) — gugur oleh uji *doublet*.
- **Running keys dari teks/buku apa pun tanpa aturan bergantung-teks** (*independent key bound*).
- **Autokey standar** (plaintext autokey, ciphertext autokey, chain cipher ber-kunci independen).
- **Cipher disk 29 posisi (Alberti)** & **kunci 2-suku (recurrence)** independen.
- **Transposisi murni** (tanpa kunci substitusi) — frekuensi huruf tetap miring seperti Inggris.
- **Kompresi / *container* / `zlib` / *magic bytes*** langsung dari byte LP2.
- **Brute-force hash SHA-512**.

## 2. MASIH TERBUKA (*High-Value Targets — Fokus Fase 4!*)
1. ***Collision-Retry Rule* (`q ≈ 0.80`) + Number Streams** (`primes`, `totient`, `prime_gaps`, `fibonacci`, `lucas`, **`OEIS A194954`**, **`missing_primes_73_1223`**, **`trailing_spaces`**) — **cocok sempurna** dengan *doublet `0,665%`* **dan** frekuensi rata `IoC = 0,03448`!
2. ***Collision-Retry Rule* + Running Key** (buku / teks LP1).
3. **Bahasa non-Inggris / *vowel-dropped*** (uji *key-free word-length KL-divergence* + *multilang scorer* terhadap Latin, Old English, German, Welsh, Russian).
4. **Secret mixed alphabet *sebelum* kunci** (*Quagmire/substitution* sebelum *keystream*).
5. **Transposisi *bersama* kunci** (bukan transposisi sendirian).
6. **Forensik visual 25 halaman LP2 bertinta merah** (penanda bab, `⁘`, `∴`, *dot-grid*, motif margin).
