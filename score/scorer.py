"""Calibrated English-in-Gematria-Primus (mod 29) scorer with null-baseline controls."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from gematria import MOD, indices_to_latin, latin_to_indices, latin_words_to_indices

# Representative Cicada/philosophical English seed text (used as fallback if no larger corpus loaded)
# At runtime we augment this with the solved LP1/LP2 texts and any loaded public-domain books!
SEED_ENGLISH_WORDS = (
    "THE AND THAT HAVE FOR NOT WITH YOU THIS BUT HIS FROM THEY WE SAY HER SHE OR AN WILL "
    "MY ONE ALL WOULD THERE THEIR WHAT SO UP OUT IF ABOUT WHO GET WHICH GO ME WHEN MAKE "
    "CAN LIKE TIME NO JUST HIM KNOW TAKE PEOPLE INTO YEAR YOUR GOOD SOME COULD THEM SEE "
    "OTHER THAN THEN NOW LOOK ONLY COME ITS OVER THINK ALSO BACK AFTER USE TWO HOW OUR "
    "WORK FIRST WELL WAY EVEN NEW WANT BECAUSE ANY THESE GIVE DAY MOST US TRUTH WISDOM "
    "DIVINITY WITHIN EMERGE PILGRIM SEEK FIND PATH LIGHT DARK MIND SPIRIT SELF KNOWLEDGE "
    "REALITY ILLUSION SURFACE CIRCUMFERENCE INSTAR SHED TUNNELING DUTY EXISTS DEEP WEB "
    "WARNING BELIEVE NOTHING BOOK EXCEPT PARABLE COMMAND INSTRUCTION WELCOME PRIME NUMBERS "
    "TOTIENT ENCRYPTED SACRED CONSUMER PRESERVATION REASON LOGIC EXPERIENCE INTUITION "
    "QUESTION EVERYTHING EVERY MAN WOMAN CHILD WORLD LIFE DEATH TIME SPACE ORDER CHAOS "
    "THEREFORE BETWEEN THROUGH BEFORE AGAINST WITHOUT WITHIN UPON UNDER ABOVE BELOW "
    "SOMEWHERE SOMETHING NOTHING EVERYTHING ALWAYS NEVER STILL AGAIN STILLNESS SILENCE "
)


class GPScorer:
    """Fast vectorized unigram/bigram/trigram scorer in Gematria Primus index space (0..28)."""

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = smoothing
        self.unigram_counts = np.full(MOD, smoothing, dtype=np.float64)
        self.bigram_counts = np.full((MOD, MOD), smoothing, dtype=np.float64)
        self.trigram_counts = np.full((MOD, MOD, MOD), smoothing * 0.25, dtype=np.float64)
        self.word_vocab: set[tuple[int, ...]] = set()
        self.word_vocab_min3: set[tuple[int, ...]] = set()
        self.trained_tokens = 0
        self._finalize()

    def train_from_text(self, text: str, include_words: bool = True) -> None:
        idxs = latin_to_indices(text)
        self.train_from_indices(idxs)
        if include_words:
            for w in latin_words_to_indices(text):
                tw = tuple(w)
                self.word_vocab.add(tw)
                if len(tw) >= 3:
                    self.word_vocab_min3.add(tw)

    def train_from_indices(self, idxs: Sequence[int]) -> None:
        if not idxs:
            return
        arr = np.asarray(idxs, dtype=np.int64) % MOD
        self.trained_tokens += len(arr)
        np.add.at(self.unigram_counts, arr, 1.0)
        if len(arr) >= 2:
            np.add.at(self.bigram_counts, (arr[:-1], arr[1:]), 1.0)
        if len(arr) >= 3:
            np.add.at(self.trigram_counts, (arr[:-2], arr[1:-1], arr[2:]), 1.0)

    def finalize(self) -> None:
        self._finalize()

    def _finalize(self) -> None:
        self.uni_logp = np.log(self.unigram_counts / self.unigram_counts.sum())
        bi_denom = self.bigram_counts.sum(axis=1, keepdims=True)
        self.bi_logp = np.log(self.bigram_counts / bi_denom)
        tri_denom = self.trigram_counts.sum(axis=2, keepdims=True)
        self.tri_logp = np.log(self.trigram_counts / tri_denom)
        self.expected_ioc = float(
            np.sum((self.unigram_counts / self.unigram_counts.sum()) ** 2)
        )
        # Uniform random baseline mean/std for unigram per char
        self.uniform_uni_mean = float(np.mean(self.uni_logp))
        self.uniform_uni_std = float(np.std(self.uni_logp))
        self.uniform_bi_mean = float(np.mean(self.bi_logp))
        self.uniform_tri_mean = float(np.mean(self.tri_logp))

    def score_unigram(self, idxs: np.ndarray | Sequence[int]) -> float:
        arr = np.asarray(idxs, dtype=np.int64) % MOD
        if arr.size == 0:
            return -99.0
        return float(self.uni_logp[arr].mean())

    def score_bigram(self, idxs: np.ndarray | Sequence[int]) -> float:
        arr = np.asarray(idxs, dtype=np.int64) % MOD
        if arr.size < 2:
            return self.score_unigram(arr)
        return float(self.bi_logp[arr[:-1], arr[1:]].mean())

    def score_trigram(self, idxs: np.ndarray | Sequence[int]) -> float:
        arr = np.asarray(idxs, dtype=np.int64) % MOD
        if arr.size < 3:
            return self.score_bigram(arr)
        return float(self.tri_logp[arr[:-2], arr[1:-1], arr[2:]].mean())

    def score_batch_unigram(self, batch: np.ndarray) -> np.ndarray:
        """batch shape: (B, L) int indices -> (B,) mean unigram log-prob."""
        return self.uni_logp[batch].mean(axis=1)

    def score_batch_bigram(self, batch: np.ndarray) -> np.ndarray:
        """batch shape: (B, L) int indices -> (B,) mean bigram log-prob."""
        return self.bi_logp[batch[:, :-1], batch[:, 1:]].mean(axis=1)

    def word_match_ratio(self, idxs: Sequence[int], word_boundaries: Sequence[int]) -> float:
        if not self.word_vocab or not word_boundaries:
            return 0.0
        n = len(idxs)
        hits = 0
        total = 0
        for i, start in enumerate(word_boundaries):
            end = word_boundaries[i + 1] if i + 1 < len(word_boundaries) else n
            if end - start >= 3:
                total += 1
                if tuple(idxs[start:end]) in self.word_vocab_min3:
                    hits += 1
        return hits / total if total else 0.0

    def full_eval(
        self,
        idxs: Sequence[int],
        word_boundaries: Sequence[int] | None = None,
        rng_trials: int = 0,
        seed: int = 42,
    ) -> dict[str, float | str]:
        arr = np.asarray(idxs, dtype=np.int64) % MOD
        uni = self.score_unigram(arr)
        bi = self.score_bigram(arr)
        tri = self.score_trigram(arr)
        ioc_val = index_of_coincidence(arr)
        dbl_rate = doublet_rate(arr)
        wm = self.word_match_ratio(arr, word_boundaries) if word_boundaries else 0.0

        # Analytical z-score for unigram vs uniform random mod 29
        n = max(1, len(arr))
        z_uni = (uni - self.uniform_uni_mean) / (self.uniform_uni_std / math.sqrt(n) + 1e-12)

        res: dict[str, float | str] = {
            "n": float(len(arr)),
            "uni": uni,
            "bi": bi,
            "tri": tri,
            "z_uni": z_uni,
            "ioc": ioc_val,
            "doublet_rate": dbl_rate,
            "word_match_3plus": wm,
            "preview": indices_to_latin(arr[:80]),
        }
        if rng_trials > 0 and len(arr) >= 3:
            rng = np.random.default_rng(seed)
            rand_batch = rng.integers(0, MOD, size=(rng_trials, len(arr)))
            rand_bi = self.score_batch_bigram(rand_batch)
            mu = float(rand_bi.mean())
            sd = float(rand_bi.std()) + 1e-12
            res["z_bi_perm"] = (bi - mu) / sd
            res["p_bi_perm"] = float((np.sum(rand_bi >= bi) + 1) / (rng_trials + 1))
        return res


def index_of_coincidence(idxs: Sequence[int] | np.ndarray) -> float:
    arr = np.asarray(idxs, dtype=np.int64) % MOD
    n = len(arr)
    if n < 2:
        return 0.0
    counts = np.bincount(arr, minlength=MOD).astype(np.float64)
    return float(np.sum(counts * (counts - 1.0)) / (n * (n - 1.0)))


def doublet_rate(idxs: Sequence[int] | np.ndarray) -> float:
    arr = np.asarray(idxs, dtype=np.int64) % MOD
    if len(arr) < 2:
        return 0.0
    return float(np.mean(arr[:-1] == arr[1:]))


def build_default_scorer(extra_texts: Iterable[str] = ()) -> GPScorer:
    sc = GPScorer()
    sc.train_from_text(SEED_ENGLISH_WORDS)
    for t in extra_texts:
        sc.train_from_text(t)
    sc.finalize()
    return sc
