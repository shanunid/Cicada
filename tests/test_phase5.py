"""Tests for Phase 5: 1231507051321 properties, SHA-256 collision-retry recovery, & OOS guard."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.phase4_collision_retry import collision_retry_encrypt, viterbi_decode_collision_retry
from attacks.phase5_lore_engines import PALINDROMIC_PRIME, gen_hash_counter_stream
from gematria import latin_to_indices
from score.scorer import build_default_scorer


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


class TestPhase5(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "LIKE THE INSTAR TUNNELING TO THE SURFACE WE MUST SHED OUR OWN "
            "CIRCUMFERENCES FIND THE DIVINITY WITHIN AND EMERGE "
            "IT IS THE DUTY OF EVERY PILGRIM TO SEEK OUT THIS PATH OF WISDOM"
        )
        self.pt = latin_to_indices(self.text)
        self.scorer = build_default_scorer([self.text])

    def test_1231507051321_palindromic_prime_properties(self) -> None:
        s = str(PALINDROMIC_PRIME)
        self.assertEqual(len(s), 13)
        self.assertEqual(s, s[::-1])
        self.assertEqual(sum(int(c) for c in s), 31)
        self.assertTrue(_is_prime(PALINDROMIC_PRIME))
        # Prime digit p first occurs at 1-indexed position p for 2,3,5,7
        for p in (2, 3, 5, 7):
            self.assertEqual(s.index(str(p)) + 1, p)

    def test_sha256_counter_collision_retry_recovery(self) -> None:
        ks = gen_hash_counter_stream("3301", "sha256", len(self.pt) * 2 + 30, fmt="colon")
        ct = collision_retry_encrypt(self.pt, ks, mode="sub", q=0.80, literal_f=False, seed=42)
        res = viterbi_decode_collision_retry(ct, ks, self.scorer, mode="sub", q=0.80, literal_f=False, beam=24)
        acc = sum(a == b for a, b in zip(res["pt"], self.pt)) / len(self.pt)
        self.assertGreater(acc, 0.85, f"Expected >85% recovery, got {acc:.2f} prev={res['preview']}")
        self.assertGreater(res["norm_score"], -3.10)

    def test_random_key_fails_oos_guard(self) -> None:
        import numpy as np

        rng = np.random.default_rng(7)
        rk = rng.integers(0, 29, size=len(self.pt) * 2 + 30).tolist()
        res = viterbi_decode_collision_retry(self.pt, rk, self.scorer, mode="sub", q=0.80, literal_f=True, beam=16)
        self.assertLess(res["norm_score"], -3.10)


if __name__ == "__main__":
    unittest.main()
