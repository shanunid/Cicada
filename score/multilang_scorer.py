"""Track 3: Key-free word-length KL-divergence & multilingual/vowel-dropped GP scorers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from gematria import MOD, latin_to_indices, latin_words_to_indices, tokenize_runes

VOWELS_GP = frozenset({1, 3, 10, 12, 18, 22, 24, 25, 26, 27, 28})  # U, O, I, EO, E, OE, A, AE, Y, IO, EA


def word_length_dist(words: Sequence[Sequence[int]], max_len: int = 14) -> np.ndarray:
    hist = np.full(max_len, 1e-6, dtype=np.float64)
    for w in words:
        k = min(len(w), max_len) - 1
        if k >= 0:
            hist[k] += 1.0
    return hist / hist.sum()


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))


def strip_vowels_gp(words: Sequence[Sequence[int]]) -> list[list[int]]:
    out = []
    for w in words:
        c = [x for x in w if x not in VOWELS_GP]
        if c:
            out.append(c)
    return out


# Built-in compact representative samples (augmented with fetched PD books when available!)
BUILTIN_SAMPLES: dict[str, str] = {
    "latin": (
        "IN PRINCIPIO CREAVIT DEUS CAELUM ET TERRAM TERRA AUTEM ERAT INANIS ET VACUA "
        "ET TENEBRAE ERANT SUPER FACIEM ABYSSI ET SPIRITUS DEI FEREBATUR SUPER AQUAS "
        "DIXITQUE DEUS FIAT LUX ET FACTA EST LUX ET VIDIT DEUS LUCEM QUOD ESSET BONA "
        "QUI HABET AURES AUDIENDI AUDIAT VERITAS VOS LIBERABIT NON SOLUM IN PANE VIVIT HOMO "
        "QUOD QUISQUE SCIT TESTIMONIUM VERITATIS EST SAPIENTIA ET INTELLIGENTIA IN CORDE HOMINIS"
    ),
    "old_english": (
        "HWAET WE GARDENA IN GEARDAGUM THEODCYNINGA THRYM GEFRUNON HU THA AETHELINGAS ELLEN FREMEDON "
        "OFT SCYLD SCEFING SCEATHENA THREATUM MONEGUM MAEHTHUM MEODOSETLA OFTEAH "
        "EGSODE EORLAS SYTHTHAN AEREST WEARTH FEASCEFT FUNDEN HE THAES FROFRE GEBAD "
        "WEAX UNDER WOLCNUM WEORTHMYNDUM THAH OTH THAET HIM AEGHWYLC THARA YMB SITTENDRA"
    ),
    "german": (
        "IM ANFANG WAR DAS WORT UND DAS WORT WAR BEI GOTT UND GOTT WAR DAS WORT "
        "DASSELBE WAR IM ANFANG BEI GOTT ALLE DINGE SIND DURCH DASSELBE GEMACHT "
        "UND OHNE DASSELBE IST NICHTS GEMACHT WAS GEMACHT IST IN IHM WAR DAS LEBEN "
        "UND DAS LEBEN WAR DAS LICHT DER MENSCHEN UND DAS LICHT SCHEINT IN DER FINSTERNIS"
    ),
    "welsh": (
        "PWYLL PENDEFIG DYFED OEDD YN ARGLWYDD AR SAITH CANTREF DYFED "
        "AC UNWAITH YR OEDDYN YN ARBERTH PRIF LLYS IDDO A MEDDWL A DDEDDFID IDDO MYNED Y HELA "
        "SEF A WNAETH YN Y GWANWYN CHWAER A BRAWD Y GWYR A OEDD YN Y CYFARCH "
        "CYNNOETH A DEUAI OLL Y GYMUNED I FYNYDD Y CYNGOR A CHYDWEITHIO YN Y BYWYD"
    ),
    "russian_translit": (
        "V NACHALE BYLO SLOVO I SLOVO BYLO U BOGA I SLOVO BYLO BOG ONO BYLO V NACHALE U BOGA "
        "VSE CHEREZ NEGO NACHALO BYT I BEZ NEGO NICHTO NE NACHALO BYT CHTO NACHALO BYT "
        "V NEM BYLA ZHIZN I ZHIZN BYLA SVET CHELOVEKOV I SVET VO TME SVETIT I TMA NE OBYALA EGO "
        "ISTINA DELAET CHELOVEKA SVOBODNYM MUROST I ZNANIE V SERDTSE KAZHDOGO CHELOVEKA"
    ),
}


def run_word_length_audit(root: Path) -> None:
    pages = json.loads((root / "data" / "lp_pages.json").read_text(encoding="utf-8"))
    unsolved = [p for p in pages if p["section"] == "LP2" and p["status"] == "UNSOLVED" and p["n_words"] >= 20]
    lp2_words = [w for p in unsolved for w in tokenize_runes(p["raw_runes"]).words]
    solved_lp1 = [p for p in pages if p["section"] == "LP1" and p["status"] == "SOLVED" and p["n_words"] >= 20]
    lp1_words = [w for p in solved_lp1 for w in tokenize_runes(p["raw_runes"]).words]

    # Build language distributions
    dists: dict[str, tuple[np.ndarray, float]] = {}
    dists["LP1_solved_baseline"] = (
        word_length_dist(lp1_words),
        float(np.mean([len(w) for w in lp1_words])),
    )
    mb_p = root / "corpora" / "mabinogion_guest.txt"
    if mb_p.exists():
        ew = latin_words_to_indices(mb_p.read_text(encoding="utf-8", errors="ignore")[5000:80000])
        dists["english_modern"] = (word_length_dist(ew), float(np.mean([len(w) for w in ew])))
        vw = strip_vowels_gp(ew)
        dists["english_vowel_dropped"] = (word_length_dist(vw), float(np.mean([len(w) for w in vw])))

    for lang, txt in BUILTIN_SAMPLES.items():
        lw = latin_words_to_indices(txt)
        dists[lang] = (word_length_dist(lw), float(np.mean([len(w) for w in lw])))

    lp2_d = word_length_dist(lp2_words)
    lp2_mean = float(np.mean([len(w) for w in lp2_words]))

    # Rank by KL divergence D_KL(LP2 || lang) — lower = CLOSER match!
    ranked = sorted(
        [(kl_divergence(lp2_d, d), lang, mlen) for lang, (d, mlen) in dists.items()],
        key=lambda x: x[0],
    )

    lines = [
        "# Track 3 — Uji *Key-Free* Panjang Kata Multibahasa & *Vowel-Dropped*",
        "",
        "> **Versi Bahasa Awam:** Tes ini **tidak butuh kunci sama sekali!** Karena sandi LP2 mempertahankan titik pemisah kata (`•`), panjang tiap kata tetap sama. Kita bandingkan pola panjang kata LP2 dengan bahasa Inggris, Inggris tanpa vokal, Latin, Old English, Welsh, Jerman, dan Rusia (transliterasi). Makin kecil skor `KL-Divergence`, makin mirip!",
        "",
        f"- **LP2 Unsolved ({len(lp2_words)} kata):** rata-rata panjang = **`{lp2_mean:.3f}` rune/kata**",
        f"- Distribusi panjang `1..10`: `{[round(float(x), 3) for x in lp2_d[:10]]}`",
        "",
        "| Peringkat | Profil Bahasa | Rata-rata Panjang | `KL(LP2 \\|\\| Lang)` (kecil = mirip!) |",
        "|---:|---|---:|---:|",
    ]
    for i, (kl, lang, mlen) in enumerate(ranked, 1):
        lines.append(f"| {i} | `{lang}` | `{mlen:.3f}` | **`{kl:.4f}`** |")

    out = root / "reports" / "phase4_languages.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    run_word_length_audit(Path(__file__).resolve().parent.parent)
