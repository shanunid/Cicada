# Kisah Lengkap Cicada 3301 (2012–2017) & Poin Pengamatan Kunci

> **Versi Bahasa Awam:** Dokumen ini merangkum **kisah asli Cicada 3301** langsung dari arsip primer (hanya yang terverifikasi kunci PGP resmi `7A35090F`) dan menghubungkan ke-5 pengamatanmu dengan fakta matematis & strategi kriptanalisis kita di Fase 5.

## 1. Lima Poin Pengamatanmu → Fakta Primer Terverifikasi

1. **"Gambar pertama dipecahkan bukan dari filter visual, melainkan isinya"** — **BENAR (`2012.md`)**
   - Gambar `1CcV1.jpg` (`509×503` — **keduanya bilangan prima!**) tidak menyembunyikan apa pun di filter warna; kuncinya adalah teks yang disisipkan di akhir file (`TIBERIVS CLAVDIVS CAESAR...`) + data tersembunyi **OutGuess**!
   - *Pelajaran untuk LP2:* jangan terjebak hanya pada efek visual; periksa **lapisan struktur/data/konsep** (*collision-retry*, `XOR`, *whitespace*, angka prima).

2. **"Gambar bebek yang menampilkan OutGuess dan Caesar"** — **BENAR (`2012.md`)**
   - `TIBERIVS CLAVDIVS CAESAR` (Kaisar Romawi ke-4 → **Caesar shift +4**) membuka link ke `m9sYK.jpg` (gambar bebek umpan bertuliskan *"WHOOOPS Just decoys this way. Looks like you can't **guess** how to get the message **out**."* → petunjuk langsung ke alat steganografi **`outguess`**!).
   - Di dalam `1CcV1.jpg` via `outguess -r`, ketemu *book code* menuju `r/a2e7j6ic78h0j`, di mana moderator **`CageThrottleUs`** (anagram *Charlotte Guest*) dan **`ImagoOnNib`** (anagram *Mabinogion*) mengarahkan ke buku ***The Mabinogion***.

3. **"Tabel rune (*Gematria Primus*) di Cicada 2 mirip teks *Liber Primus*"** — **BENAR (`2013.md`)**
   - Di 2013, tweet heksadesimal **`@1231507051321`** di-**XOR** dengan file audio **`761.mp3`** (*The Instar Emergence*) → menghasilkan gambar **`gematria-primus.jpg`**!
   - Di dalam `gematria-primus.jpg` via `outguess`, ditemukan pesan PGP berisi **campuran tab & spasi** → diubah ke biner → ASCII → `emiwp4muu2ktwknf.onion`!
   - *Fakta angka menarik:* `"The Instar Emergence"` punya jumlah *Gematria* **`761`** (prima); durasi lagu `2:47 = 167 detik` (kebalikan `761`, juga prima!); dan **`Parable 1,595,277,641`** = hasil kali jumlah *Gematria* ketiga baris puisi *Parable*!

4. **"Email `c1231507051321@gmail.com` dan Twitter `@1231507051321` bukan angka biasa"** — **100% TEPAT!**
   - **`1231507051321`** adalah **bilangan prima palindrom 13 digit** (terbaca sama dari depan & belakang, tidak bisa dibagi selain 1 dan dirinya sendiri).
   - Jumlah seluruh digitnya: `1+2+3+1+5+0+7+0+5+1+3+2+1 =` **`31`** (prima, kebalikan `13`!).
   - Terkenal di *The Prime Pages*: bilangan prima palindrom terkecil di mana setiap digit prima **`2, 3, 5, 7`** pertama kali muncul tepat di posisi ke-**`2`, `3`, `5`, dan `7`**!
   - Karena itu di Fase 5 kita langsung menguji **`1231507051321`** (dan `1595277641`, `1259`, `761`, `167`, `3301`, `1033`, `845145127`, `509*503*3301`) sebagai **digit stream, PRNG seed, dan SHA-256/512 hash-chain seed** (baik langsung maupun di bawah aturan **`collision-retry`**)!

5. **Ringkasan Peta Besar Cicada (2012–2017)**
   - **2012:** Caesar +4 → OutGuess → *Mabinogion* → Telepon prima (`509×503×3301`) → Tor Onion → 14 koordinat GPS poster fisik (QR) → *Agrippa*, *Lady of Shalott*, *Blake (Marriage of Heaven & Hell)*, MIDI → Pesan penutup PGP `vjuNp.jpg` (`P.S.` 3-baris matriks).
   - **2013:** OutGuess → *Liber AL vel Legis* → Linux ISO `3301` + `761.mp3` → XOR tweet `@1231507051321` = **`gematria-primus.jpg`** → *tab/space binary* → Telnet *missing primes* `73..1223` → *Shamir's Secret Sharing* (`SSSS`, 5 dari 10) → *cookies* `167` & `761`.
   - **2014:** OutGuess → *Self-Reliance* (Emerson) → RSA brute-force → ***Liber Primus*** (`75` halaman: **17 LP1 + 2 LP2 (`56–57`) terpecahkan; 55–56 halaman LP2 masih terkunci**).
   - **2016:** Pesan PGP `4gq25.jpg`: *"Liber Primus is the way. Its words are the map, their meaning is the road, and their numbers are the direction."*
   - **2017:** Pesan PGP terakhir terverifikasi (`7A35090F`, 4 Apr 2017): *"Beware false paths. Always verify PGP signature from 7A35090F."*
