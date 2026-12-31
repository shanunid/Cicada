"""Download and title-verify public-domain Cicada & ancient/esoteric corpora."""

from __future__ import annotations

import html
import re
import urllib.request
from pathlib import Path

HDR = {"User-Agent": "Mozilla/5.0 (compatible; cicada-lp-research/3.0)"}

# (filename, url, kind, expected_substring_in_text)
BOOKS: list[tuple[str, str, str, str]] = [
    ("mabinogion_guest.txt", "https://www.gutenberg.org/cache/epub/5160/pg5160.txt", "txt", "mabinogion"),
    ("blake_marriage_heaven_hell.txt", "https://www.gutenberg.org/cache/epub/45315/pg45315.txt", "txt", "marriage of heaven and hell"),
    ("blake_songs_innocence_exp.txt", "https://www.gutenberg.org/cache/epub/1934/pg1934.txt", "txt", "songs of innocence"),
    ("emerson_essays_first.txt", "https://www.gutenberg.org/cache/epub/2944/pg2944.txt", "txt", "self-reliance"),
    ("tennyson_poems.txt", "https://www.gutenberg.org/cache/epub/8601/pg8601.txt", "txt", "shalott"),
    ("tao_te_ching_legge.txt", "https://www.gutenberg.org/cache/epub/216/pg216.txt", "txt", "tao"),
    ("epic_of_gilgamesh_ast.txt", "https://www.gutenberg.org/cache/epub/11000/pg11000.txt", "txt", "gilgamesh"),
    ("egyptian_book_of_dead_budge.txt", "https://www.gutenberg.org/cache/epub/69566/pg69566.txt", "txt", "book of the dead"),
    ("diamond_sutra_gemmell.txt", "https://www.gutenberg.org/cache/epub/64623/pg64623.txt", "txt", "diamond sutra"),
    ("kjv_bible_full.txt", "https://www.gutenberg.org/cache/epub/10/pg10.txt", "txt", "in the beginning god created"),
    ("kybalion.txt", "https://www.gutenberg.org/cache/epub/14209/pg14209.txt", "txt", "kybalion"),
    ("bhagavad_gita_arnold.txt", "https://www.gutenberg.org/cache/epub/2388/pg2388.txt", "txt", "arjuna"),
    ("i_ching_legge.txt", "https://www.gutenberg.org/cache/epub/24869/pg24869.txt", "txt", "yi king"),
    ("liber_al_vel_legis.txt", "https://sacred-texts.com/oto/engccxx.htm", "html", "had! the manifestation of nuit"),
    ("gospel_of_thomas.txt", "https://sacred-texts.com/chr/thomas.htm", "html", "secret sayings"),
    ("corpus_hermeticum_mead.txt", "https://sacred-texts.com/chr/herm/herm1.htm", "html", "poimandres"),
    ("emerald_tablet.txt", "https://sacred-texts.com/alc/emerald.htm", "html", "without lying"),
]


def _clean_html(raw: str) -> str:
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def fetch_all(out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ok_names: list[str] = []
    for fname, url, kind, check_str in BOOKS:
        p = out_dir / fname
        if p.exists() and p.stat().st_size > 500:
            ok_names.append(fname)
            print(f"SKIP {fname} ({p.stat().st_size:,} B)")
            continue
        try:
            req = urllib.request.Request(url, headers=HDR)
            raw = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", errors="ignore")
            txt = _clean_html(raw) if kind == "html" else raw
            if check_str not in txt.lower():
                print(f"REJECT {fname}: expected '{check_str}' not found (wrong book/page?)")
                continue
            p.write_text(txt, encoding="utf-8")
            ok_names.append(fname)
            print(f"OK   {fname} ({len(txt):,} chars)")
        except Exception as e:
            print(f"FAIL {fname}: {e}")
    return ok_names


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    names = fetch_all(root / "corpora")
    print(f"\nVerified corpora ready: {len(names)}/{len(BOOKS)}")
