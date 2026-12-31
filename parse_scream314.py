"""Parse scream314/cicada3301/pages_and_ciphers.md into clean structured LP1 + LP2 page records."""

from __future__ import annotations

import json
import re
from pathlib import Path

from gematria import tokenize_runes


def parse_pages_and_ciphers(md_path: Path) -> list[dict]:
    text = md_path.read_text(encoding="utf-8")
    # Split into LP1 and LP2 sections
    parts = re.split(r"^#\s+(LP[12])\s*$", text, flags=re.MULTILINE)
    records: list[dict] = []
    current_sec = "UNKNOWN"

    i = 1
    while i < len(parts):
        sec = parts[i].strip()
        body = parts[i + 1]
        i += 2
        current_sec = sec

        # Match each table row <tr>...</tr>
        for row_idx, tr in enumerate(re.findall(r"<tr>(.*?)</tr>", body, flags=re.DOTALL)):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, flags=re.DOTALL)
            if len(tds) < 3:
                continue
            page_range = re.sub(r"<[^>]+>", "", tds[0]).strip()
            cipher_desc = re.sub(r"<[^>]+>", "", tds[1]).strip()
            pre_match = re.search(r"<PRE>(.*?)</PRE>", tds[2], flags=re.DOTALL | re.IGNORECASE)
            raw_text = pre_match.group(1).strip() if pre_match else re.sub(r"<[^>]+>", "", tds[2]).strip()
            # Unescape basic HTML entities if any
            raw_text = (
                raw_text.replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", '"')
            )
            stream = tokenize_runes(raw_text)
            if stream.indices or page_range:
                status = "UNSOLVED" if cipher_desc.strip() in ("?", "") else "SOLVED"
                records.append(
                    {
                        "section": current_sec,
                        "row": row_idx,
                        "range": page_range,
                        "cipher": cipher_desc,
                        "status": status,
                        "n_runes": len(stream.indices),
                        "n_words": len(stream.words),
                        "raw_runes": raw_text,
                    }
                )
    return records


def main() -> None:
    root = Path(__file__).resolve().parent
    src = root / "sources" / "scream314" / "pages_and_ciphers.md"
    out = root / "data" / "lp_pages.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = parse_pages_and_ciphers(src)
    out.write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")

    lp1 = [r for r in recs if r["section"] == "LP1"]
    lp2 = [r for r in recs if r["section"] == "LP2"]
    print(f"Parsed {len(recs)} entries -> LP1: {len(lp1)}, LP2: {len(lp2)}")
    for r in lp2[:12]:
        print(f"  [{r['section']} row {r['row']}] {r['range']} | {r['status']} | runes={r['n_runes']} | words={r['n_words']} | cipher={r['cipher'][:50]}")
    print("  ...")
    for r in lp2[-4:]:
        print(f"  [{r['section']} row {r['row']}] {r['range']} | {r['status']} | runes={r['n_runes']} | words={r['n_words']} | cipher={r['cipher'][:50]}")


if __name__ == "__main__":
    main()
