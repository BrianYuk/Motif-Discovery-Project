"""Background models for the classical methods, and the window preparation they share.

A background model gives the probability of a sequence when it carries no motif.
Three choices:

  * a fixed tuple of four base probabilities (the original uniform 0.25 model);
  * "order0": base frequencies estimated from the input sequences;
  * "order1": a first-order Markov chain (each base depends on the one before)
    estimated from the input sequences.

Both estimates count both strands, so they are the same for a sequence set and
its reverse complement. An order-1 model holds the dinucleotide frequencies of
the input, which is the information the CNN's dinucleotide-shuffled negatives
carry; giving it to EM and Gibbs sampling puts all three methods on the same
footing (see the methodology notes in README).
"""
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PSEUDOCOUNT = 1.0


def revcomp_X(X: np.ndarray) -> np.ndarray:
    """Reverse complement of an (N, L) int array (A=0, C=1, G=2, T=3)."""
    return (3 - X[:, ::-1]).astype(X.dtype)


@dataclass
class Background:
    order: int
    base: np.ndarray            # (4,) probabilities
    trans: np.ndarray = None    # (4, 4) P(next | previous), order 1 only

    def position_logprob(self, X: np.ndarray) -> np.ndarray:
        """(N, L) log-probability of each base given the model (and the base before it)."""
        lp = np.log(self.base)[X].astype(float)
        if self.order == 1:
            lp[:, 1:] = np.log(self.trans)[X[:, :-1], X[:, 1:]]
        return lp

    def window_logprob(self, X: np.ndarray, width: int) -> np.ndarray:
        """(N, L-W+1) background log-probability of every W-long window."""
        lp = self.position_logprob(X)
        if self.order == 1:
            # the first base of a window is scored by its base frequency, not by
            # the base before the window, so a window's score does not depend on
            # its flank (as in MEME's background handling)
            first = np.log(self.base)[X]
            lp_first = first
        else:
            lp_first = lp
        csum = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(lp, axis=1)], axis=1)
        m = X.shape[1] - width + 1
        inner = csum[:, width:width + m] - csum[:, 1:1 + m]   # bases 2..W of each window
        return lp_first[:, :m] + inner


def fit_background(X: np.ndarray, order: int) -> Background:
    """Estimate an order-0 or order-1 background from sequences, counting both strands."""
    both = np.concatenate([X, revcomp_X(X)])
    base = np.bincount(both.ravel(), minlength=4).astype(float) + PSEUDOCOUNT
    base /= base.sum()
    if order == 0:
        return Background(0, base)
    if order == 1:
        pairs = both[:, :-1] * 4 + both[:, 1:]
        counts = np.bincount(pairs.ravel(), minlength=16).reshape(4, 4).astype(float) + PSEUDOCOUNT
        return Background(1, base, counts / counts.sum(axis=1, keepdims=True))
    raise ValueError("background order must be 0 or 1")


def make_background(spec, X: np.ndarray) -> Background:
    """`spec` is a 4-tuple of probabilities, "order0" or "order1"."""
    if isinstance(spec, str):
        if spec not in ("order0", "order1"):
            raise ValueError(f"unknown background {spec!r}")
        return fit_background(X, int(spec[-1]))
    base = np.asarray(spec, dtype=float)
    return Background(0, base / base.sum())


@dataclass
class Windows:
    """Every candidate site of every sequence, on one or both strands.

    win[n, a] holds the W bases of candidate a in motif orientation; for a < m
    it is the forward window starting at a, for a >= m it is window a - m of the
    reverse-complemented sequence. bgw[n, a] is its background log-probability.
    """
    win: np.ndarray      # (N, M, W)
    bgw: np.ndarray      # (N, M)
    m: int               # windows per strand
    seq_len: int
    both_strands: bool

    @property
    def width(self):
        return self.win.shape[-1]

    def locate(self, a: int):
        """Candidate index -> (forward start position, strand)."""
        if a < self.m:
            return int(a), "+"
        return int(self.seq_len - self.width - (a - self.m)), "-"

    def same_strand(self, a: int, b: int) -> bool:
        return (a < self.m) == (b < self.m) and 0 <= b < self.win.shape[1]


def prepare(X: np.ndarray, width: int, background=(0.25,) * 4, both_strands=False) -> Windows:
    bg = make_background(background, X)
    win = sliding_window_view(X, width, axis=1)
    bgw = bg.window_logprob(X, width)
    if both_strands:
        Xr = revcomp_X(X)
        win = np.concatenate([win, sliding_window_view(Xr, width, axis=1)], axis=1)
        bgw = np.concatenate([bgw, bg.window_logprob(Xr, width)], axis=1)
    return Windows(np.ascontiguousarray(win), bgw, X.shape[1] - width + 1, X.shape[1], both_strands)
