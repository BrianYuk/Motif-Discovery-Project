"""Real-data check on ENCODE peak sequences (data/encode/, see scripts/fetch_encode.py).

There is no planted motif, so a found motif is scored by how well it tells held-out
binding-site sequences from dinucleotide-shuffled copies of them (AUROC).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .alphabet import encode_all
from .background import prepare
from .shuffle import dinucleotide_shuffle

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "encode"
SHUFFLE_SEED = 0        # fixed, so every motif is scored against the same negatives
MIN_PROB = 1e-4


@lru_cache(maxsize=None)
def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def load(factor: str) -> dict:
    return _read(DATA_DIR / f"{factor}.json")


def sample_peaks(factor: str, n_seqs: int, seed: int) -> list:
    """n_seqs different training sequences; the same seed gives the same ones."""
    train = load(factor)["train"]
    idx = np.random.default_rng(seed).choice(len(train), size=n_seqs, replace=False)
    return [train[i] for i in idx]


def best_scores(seqs, pwm) -> np.ndarray:
    """Best log-odds score of the motif in each sequence, on either strand."""
    p = np.clip(np.asarray(pwm, dtype=float), MIN_PROB, None)
    p = p / p.sum(axis=0, keepdims=True)
    logodds = np.log(p / 0.25)
    width = p.shape[1]
    win = prepare(encode_all(seqs), width, both_strands=True).win
    return logodds[win, np.arange(width)].sum(axis=2).max(axis=1)


def auroc(pos, neg) -> float:
    """P(positive > negative), ties counting half (Mann-Whitney U from ranks)."""
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def real_and_shuffled(factor: str):
    test = load(factor)["test"]
    rng = np.random.default_rng(SHUFFLE_SEED)
    return test, [dinucleotide_shuffle(s, rng) for s in test]


def discrimination(factor: str, pwm) -> float:
    real, shuffled = real_and_shuffled(factor)
    return auroc(best_scores(real, pwm), best_scores(shuffled, pwm))
