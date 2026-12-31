"""Planted positive controls for Phase 3 LP2 Engine Lab & Skip-Aware Beam Decoder."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attacks.phase3_engines import (
    _mat2_inv_mod29,
    chaocipher_decrypt,
    chaocipher_encrypt,
    gen_lcg,
    hill2_crib_drag,
    hill2_decrypt,
    sweep_prngs,
)
from attacks.skip_beam_decoder import beam_decode_skip_aware
from gematria import MOD, latin_to_indices, latin_words_to_indices
from score.scorer import build_default_scorer


class TestPhase3Engines(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (
            "LIKE THE INSTAR TUNNELING TO THE SURFACE WE MUST SHED OUR OWN "
            "CIRCUMFERENCES FIND THE DIVINITY WITHIN AND EMERGE "
            "IT IS THE DUTY OF EVERY PILGRIM TO SEEK OUT THIS PATH OF WISDOM"
        )
        self.pt = latin_to_indices(self.text)
        self.words = latin_words_to_indices(self.text)
        self.wb = []
        pos = 0
        for w in self.words:
            self.wb.append(pos)
            pos += len(w)
        self.scorer = build_default_scorer([self.text])

    def test_chaocipher_mod29_exact_roundtrip(self) -> None:
        L = list(range(MOD))
        R = list(reversed(range(MOD)))
        ct = chaocipher_encrypt(self.pt, L, R)
        dec = chaocipher_decrypt(ct, L, R)
        self.assertEqual(dec, self.pt)

    def test_hill2x2_crib_drag_exact_recovery(self) -> None:
        # Invertible 2x2 matrix mod 29: K = (5, 7, 3, 11), det = 55-21 = 34 = 5 mod 29
        K = (5, 7, 3, 11)
        inv_K = _mat2_inv_mod29(K)
        self.assertIsNotNone(inv_K)
        a, b, c, d = K
        arr = np.asarray(self.pt[: (len(self.pt) // 2) * 2], dtype=np.int64)
        ct = np.empty_like(arr)
        ct[0::2] = (a * arr[0::2] + b * arr[1::2]) % MOD
        ct[1::2] = (c * arr[0::2] + d * arr[1::2]) % MOD
        n_tests, top = hill2_crib_drag(ct.tolist(), self.wb, self.scorer, top_k=5)
        self.assertGreater(n_tests, 50)
        self.assertGreater(top[0]["bi_score"], -2.8)
        self.assertIn("INSTAR", top[0]["preview"])

    def test_prng_sweep_recovers_lcg_seed(self) -> None:
        secret_seed = 3301
        ks = gen_lcg("glibc", secret_seed, len(self.pt))
        ct = ((np.asarray(self.pt) + ks) % MOD).tolist()
        n_tests, top = sweep_prngs(ct, self.scorer, seeds=[1, 761, 1033, 3301, 9999], top_k=5)
        self.assertGreater(n_tests, 10)
        self.assertIn("glibc:s=3301:sub", top[0]["label"])

    def test_skip_aware_beam_recovers_key_skipped_running_key(self) -> None:
        """Prove beam decoder recovers >85% of English even when 3 hidden key-skips break rigid 1:1!"""
        key_text = (
            "WHEN IN THE COURSE OF HUMAN EVENTS IT BECOMES NECESSARY FOR ONE PEOPLE "
            "TO DISSOLVE THE POLITICAL BANDS WHICH HAVE CONNECTED THEM WITH ANOTHER "
            "AND TO ASSUME AMONG THE POWERS OF THE EARTH THE SEPARATE AND EQUAL STATION "
            "TO WHICH THE LAWS OF NATURE AND OF NATURES GOD ENTITLE THEM "
            "A DECENT RESPECT TO THE OPINIONS OF MANKIND REQUIRES THAT THEY SHOULD DECLARE"
        )
        key = latin_to_indices(key_text)
        # Encrypt with 3 hidden key-skips (at ct positions 15, 35, 60) -> completely destroys rigid 1:1!
        skip_at = {15, 35, 60}
        pt_slice = self.pt[:80]
        ct = []
        j = 0
        for i, p in enumerate(pt_slice):
            if i in skip_at:
                j += 1  # hidden key-skip!
            ct.append((p + key[j]) % MOD)
            j += 1

        # Verify rigid 1:1 fails badly
        rigid_pt = [(c - k) % MOD for c, k in zip(ct, key)]
        rigid_acc = sum(a == b for a, b in zip(rigid_pt, pt_slice)) / len(pt_slice)
        self.assertLess(rigid_acc, 0.30, f"Rigid should break after skips, got acc={rigid_acc:.2f}")

        # Verify skip-aware beam recovers >85%!
        res = beam_decode_skip_aware(
            ct, key, self.scorer, mode="sub", beam_width=96, max_key_skip=1, skip_penalty=3.0, hold_penalty=4.5
        )
        beam_acc = sum(a == b for a, b in zip(res["pt"], pt_slice)) / len(pt_slice)
        self.assertGreater(beam_acc, 0.85, f"Beam should recover >85%, got acc={beam_acc:.2f} prev={res['preview']}")


if __name__ == "__main__":
    unittest.main()
