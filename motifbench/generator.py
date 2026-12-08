from dataclasses import dataclass, field

import numpy as np

from .alphabet import decode, revcomp_pwm


@dataclass
class Dataset:
    sequences: list          # list of ACGT strings, all the same length
    sites: list              # start position per sequence, or None if no site was planted
    pwm: np.ndarray          # 4 x W planted matrix
    params: dict = field(default_factory=dict)
    all_sites: list = None   # per sequence, every planted site as (start, strand); None = same as `sites`

    def planted(self):
        """Per sequence, the list of planted site starts (empty if none)."""
        if self.all_sites is not None:
            return [[p for p, _ in s] for s in self.all_sites]
        return [[] if s is None else [s] for s in self.sites]

    @property
    def width(self) -> int:
        return self.pwm.shape[1]


def sample_site(pwm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Draw one W-long site, one base per column from that column's probabilities.
    cum = np.cumsum(pwm, axis=0)
    u = rng.random(pwm.shape[1])
    return (u[None, :] > cum).sum(axis=0).astype(np.int8)


def generate_dataset(
    pwm: np.ndarray,
    n_seqs: int,
    seq_len: int = 200,
    frac_with_site: float = 1.0,
    seed: int = 0,
    background=(0.25, 0.25, 0.25, 0.25),
) -> Dataset:
    # Random background sequences; a chosen share get one planted site (forward strand).
    pwm = np.asarray(pwm, dtype=float)
    width = pwm.shape[1]
    if seq_len < width:
        raise ValueError("sequences must be at least as long as the motif")
    rng = np.random.default_rng(seed)
    X = rng.choice(4, size=(n_seqs, seq_len), p=np.asarray(background)).astype(np.int8)
    n_sites = int(round(frac_with_site * n_seqs))
    carriers = set(rng.choice(n_seqs, size=n_sites, replace=False).tolist())
    sites = []
    for n in range(n_seqs):
        if n in carriers:
            pos = int(rng.integers(0, seq_len - width + 1))
            X[n, pos:pos + width] = sample_site(pwm, rng)
            sites.append(pos)
        else:
            sites.append(None)
    params = dict(n_seqs=n_seqs, seq_len=seq_len, frac_with_site=frac_with_site, seed=seed)
    return Dataset([decode(row) for row in X], sites, pwm, params)


# ----------------------------------------------------------------------------
# "Realistic" generator: differs from the ZOOPS model that EM and Gibbs assume.
#
#  * background: a first-order Markov chain with human-like base composition
#    (A/T 29.5%, C/G 20.5%) and CpG depleted to a quarter of its independent
#    frequency; this is a synthetic model, not one fitted to a genome;
#  * a carrier gets 1 to 3 non-overlapping sites (1 + Binomial(2, 0.25));
#  * each site lands on either strand with equal probability.
# ----------------------------------------------------------------------------

HUMANLIKE_BASE = np.array([0.295, 0.205, 0.205, 0.295])
CPG_DEPLETION = 0.25


def humanlike_markov(base=HUMANLIKE_BASE, cpg=CPG_DEPLETION):
    """Order-1 transition matrix P(next | previous): next drawn from `base`,
    with C->G scaled by `cpg` and the row renormalised."""
    trans = np.tile(np.asarray(base, float), (4, 1))
    trans[1, 2] *= cpg
    return trans / trans.sum(axis=1, keepdims=True)


def sample_markov(n_seqs, seq_len, rng, base=HUMANLIKE_BASE, trans=None):
    trans = humanlike_markov() if trans is None else trans
    cum = np.cumsum(trans, axis=1)
    X = np.empty((n_seqs, seq_len), dtype=np.int8)
    X[:, 0] = rng.choice(4, size=n_seqs, p=base)
    u = rng.random((n_seqs, seq_len))
    for l in range(1, seq_len):
        X[:, l] = (u[:, l, None] > cum[X[:, l - 1]]).sum(axis=1)
    return X


def generate_realistic(pwm, n_seqs, seq_len=200, frac_with_site=1.0, seed=0,
                       max_extra=2, p_extra=0.25):
    pwm = np.asarray(pwm, dtype=float)
    width = pwm.shape[1]
    rc = revcomp_pwm(pwm)
    rng = np.random.default_rng(seed)
    X = sample_markov(n_seqs, seq_len, rng)
    n_carriers = int(round(frac_with_site * n_seqs))
    carriers = set(rng.choice(n_seqs, size=n_carriers, replace=False).tolist())
    all_sites = []
    for n in range(n_seqs):
        placed = []
        if n in carriers:
            k = 1 + int(rng.binomial(max_extra, p_extra))
            for _ in range(100):                      # rejection sampling for non-overlap
                if len(placed) == k:
                    break
                pos = int(rng.integers(0, seq_len - width + 1))
                if any(abs(pos - q) < width for q, _ in placed):
                    continue
                strand = "+" if rng.random() < 0.5 else "-"
                X[n, pos:pos + width] = sample_site(pwm if strand == "+" else rc, rng)
                placed.append((pos, strand))
            placed.sort()
        all_sites.append(placed)
    sites = [s[0][0] if s else None for s in all_sites]
    params = dict(n_seqs=n_seqs, seq_len=seq_len, frac_with_site=frac_with_site, seed=seed,
                  generator="realistic")
    return Dataset([decode(row) for row in X], sites, pwm, params, all_sites)


def flatten_to_ic(pwm, target_bits, tol=1e-4):
    """Mix a PWM with the uniform distribution, p' = lam*p + (1-lam)/4, choosing
    lam by bisection so the information content is `target_bits`. Gives weaker
    versions of real motifs with the same consensus."""
    from .metrics import information_content
    pwm = np.asarray(pwm, dtype=float)
    if information_content(pwm) <= target_bits:
        return pwm.copy()
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        lam = (lo + hi) / 2
        if information_content(lam * pwm + (1 - lam) / 4) < target_bits:
            lo = lam
        else:
            hi = lam
    return hi * pwm + (1 - hi) / 4
