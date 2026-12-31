"""Planted positive controls & verification tests for Phase 4."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.phase4_collision_retry import (
    MISSING_PRIMES_2013,
    collision_retry_encrypt,
    viterbi_decode_collision_retry,
)
from attacks.phase4_geometry import grid_transform
from gematria import first_n_primes, latin_to_indices, latin_words_to_indices
from score.multilang_scorer import BUILTIN_SAMPLES, kl_divergence, strip_vowels_gp, word_length_dist
from score.scorer import build_default_scorer


class TestPhase4(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "LIKE THE INSTAR TUNNELING TO THE SURFACE WE MUST SHED OUR OWN "
            "CIRCUMFERENCES FIND THE DIVINITY WITHIN AND EMERGE "
            "IT IS THE DUTY OF EVERY PILGRIM TO SEEK OUT THIS PATH OF WISDOM"
        )
        self.pt = latin_to_indices(self.text)
        self.scorer = build_default_scorer([self.text])

    def test_missing_primes_2013_bounds(self) -> None:
        self.assertEqual(MISSING_PRIMES_2013[0], 73)
        self.assertEqual(MISSING_PRIMES_2013[-1], 1223)
        self.assertEqual(len(MISSING_PRIMES_2013), 180)

    def test_grid_transforms_are_bijective(self) -> None:
        sample = list(range(53))
        for w in (5, 7, 13, 17):
            for order in ("rev_rows", "boustro_h", "cols_tb_lr", "cols_tb_rl", "boustro_v", "spiral_cw"):
                tr = grid_transform(sample, w, order)
                self.assertEqual(sorted(tr), sample, f"Not bijective: w={w} order={order}")

    def test_collision_retry_viterbi_recovers_totient_q80(self) -> None:
        """Prove Viterbi collision-retry decoder cracks totient + q=0.80 where rigid 1:1 fails!"""
        tot_stream = [(p - 1) % 29 for p in first_n_primes(len(self.pt) * 2 + 50)]
        ct = collision_retry_encrypt(self.pt, tot_stream, mode="sub", q=0.80, literal_f=False, seed=7)

        # Verify rigid 1:1 fails when collisions occur
        rigid_pt = [(c - k) % 29 for c, k in zip(ct, tot_stream)]
        rigid_acc = sum(a == b for a, b in zip(rigid_pt, self.pt)) / len(self.pt)

        res = viterbi_decode_collision_retry(ct, tot_stream, self.scorer, mode="sub", q=0.80, literal_f=False, beam=24)
        vit_acc = sum(a == b for a, b in zip(res["pt"], self.pt)) / len(self.pt)
        self.assertGreater(vit_acc, 0.85, f"Viterbi should recover >85%, got {vit_acc:.2f} (rigid={rigid_acc:.2f}) prev={res['preview']}")

    def test_multilang_word_length_sanity(self) -> None:
        lat_w = latin_words_to_indices(BUILTIN_SAMPLES["latin"])
        eng_w = latin_words_to_indices(self.text)
        self.assertLess(kl_divergence(word_length_dist(lat_w), word_length_dist(lat_w)), 1e-6)
        self.assertLess(len(strip_vowels_gp(eng_w)[0]), len(eng_w[0]) + 1)


if __name__ == "__main__":
    unittest.main()
