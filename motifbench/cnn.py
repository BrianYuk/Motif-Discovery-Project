import numpy as np

from .alphabet import one_hot
from .shuffle import dinucleotide_shuffle
from .alphabet import decode, encode_all


def _torch():
    import torch  # imported lazily so EM and Gibbs work without PyTorch
    return torch


def build_model(width: int, n_filters: int, both_strands: bool = False):
    torch = _torch()
    nn = torch.nn

    class MotifCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(4, n_filters, kernel_size=width)
            self.out = nn.Linear(n_filters, 1)

        def activations(self, x):                 # (B, 4, L) -> (B, F, m), or (B, F, 2m) with both strands
            a = torch.relu(self.conv(x))
            if both_strands:
                # reverse complement = reverse the positions and the A,C,G,T channel order;
                # the same filters scan it, so a filter detects its motif on either strand
                a = torch.cat([a, torch.relu(self.conv(x.flip(1).flip(2)))], dim=2)
            return a

        def forward(self, x):                     # global max-pool over positions
            return self.out(self.activations(x).amax(dim=2)).squeeze(1)

    return MotifCNN()


def make_training_set(X: np.ndarray, rng: np.random.Generator):
    # Positives = the sequences; negatives = one dinucleotide shuffle of each.
    neg = encode_all([dinucleotide_shuffle(decode(row), rng) for row in X])
    data = np.concatenate([one_hot(X), one_hot(neg)])
    labels = np.concatenate([np.ones(len(X)), np.zeros(len(neg))]).astype(np.float32)
    return data, labels


def train(model, data, labels, rng, epochs=100, batch_size=64, lr=1e-2,
          weight_decay=1e-4, val_frac=0.2, patience=15):
    """Train with Adam. With val_frac > 0, hold out that share for early stopping and
    keep the best state; with val_frac = 0, train on everything for exactly `epochs`."""
    torch = _torch()
    if not val_frac:
        return _train_fixed(model, data, labels, rng, epochs, batch_size, lr, weight_decay)
    idx = rng.permutation(len(data))
    n_val = max(1, int(len(data) * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    xt, yt = torch.from_numpy(data[tr_idx]), torch.from_numpy(labels[tr_idx])
    xv, yv = torch.from_numpy(data[val_idx]), torch.from_numpy(labels[val_idx])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_loss, best_state, bad = np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(xt))
        for start in range(0, len(order), batch_size):
            b = torch.from_numpy(order[start:start + batch_size])
            opt.zero_grad()
            loss = loss_fn(model(xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(xv), yv))
        if v < best_loss - 1e-4:
            best_loss, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return {"val_loss": best_loss, "epochs": epoch + 1, "early_stopped": epoch + 1 < epochs}


def _train_fixed(model, data, labels, rng, epochs, batch_size, lr, weight_decay):
    torch = _torch()
    x, y = torch.from_numpy(data), torch.from_numpy(labels)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(order), batch_size):
            b = torch.from_numpy(order[start:start + batch_size])
            opt.zero_grad()
            loss_fn(model(x[b]), y[b]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        train_loss = float(loss_fn(model(x), y))
    return {"train_loss": train_loss, "epochs": epochs, "early_stopped": False}


def filter_counts(acts: np.ndarray, win: np.ndarray, threshold_frac=0.5):
    # Base counts of every window whose activation exceeds threshold_frac x the filter's max
    width = win.shape[-1]
    peak = acts.max()
    counts = np.zeros((4, width))
    if peak > 0:
        n_idx, a_idx = np.nonzero(acts > threshold_frac * peak)
        cols = np.arange(width)
        for n, a in zip(n_idx, a_idx):
            np.add.at(counts, (win[n, a], cols), 1.0)
    return counts


def counts_to_pwm(counts, pseudocount=0.25):
    return (counts + pseudocount) / (counts.sum(axis=0) + 4 * pseudocount)


def filter_to_pwm(acts: np.ndarray, win: np.ndarray, threshold_frac=0.5, pseudocount=0.25):
    return counts_to_pwm(filter_counts(acts, win, threshold_frac), pseudocount)


def merge_filters(counts_by_filter, gain, best, min_gain_frac=0.5, min_similarity=0.5):
    """Merged readout: start from the best filter's counts and add the counts of every
    other filter whose gain is at least `min_gain_frac` of the best gain and whose PWM
    matches the best filter's PWM (similarity >= `min_similarity`) at some offset and
    strand. Each added filter is reverse-complemented and shifted into the best filter's
    frame first. Returns the merged counts and the filters used."""
    from .alphabet import revcomp_pwm
    from .metrics import pwm_similarity
    ref = counts_by_filter[best]
    merged, used = ref.copy(), [int(best)]
    width = ref.shape[1]
    ref_pwm = counts_to_pwm(ref)
    for f in np.argsort(-gain):
        if f == best or gain[f] <= 0 or gain[f] < min_gain_frac * gain[best]:
            continue
        c = counts_by_filter[f]
        sim = pwm_similarity(counts_to_pwm(c), ref_pwm)
        if sim["score"] < min_similarity:
            continue
        if sim["strand"] == "-":
            c = revcomp_pwm(c)
        o = sim["offset"]                       # column j of filter f sits at column j + o of the best filter
        for j in range(width):
            if 0 <= j + o < width:
                merged[:, j + o] += c[:, j]
        used.append(int(f))
    return merged, used


def trim_to_width(counts, width):
    """Offset of the `width`-column window with the most information content."""
    p = counts_to_pwm(counts)
    ic = (p * np.log2(p / 0.25)).sum(axis=0)
    sums = np.convolve(ic, np.ones(width), mode="valid")
    return int(np.argmax(sums))


def find_motif_cnn(X, width, seed=0, n_filters=16, background=None, both_strands=False,
                   filter_width=None, site_quantile=0.95, **train_kwargs) -> dict:
    """Train the CNN and read out a motif two ways from the same model: the single
    best filter (`pwm`) and the merged readout over similar strong filters
    (`extra["pwm_merged"]`). `background` is accepted for a common interface and
    ignored: the CNN learns the background from the shuffled negatives.
    filter_width is a minimum (never narrower than the motif). With filter_width > width
    the filters are wider than the motif (a filter of
    exactly the motif width often learns a shifted fragment); each readout is then
    trimmed to the `width` columns with the most information content.
    A sequence gets a predicted site where the chosen filter's best activation
    exceeds the `site_quantile` quantile of its best activations on the shuffled
    negatives, so about 5% of motif-free sequences get a (false) site."""
    torch = _torch()
    from .background import prepare

    torch.manual_seed(seed)
    torch.set_num_threads(1)              # same floating-point results on any machine size
    rng = np.random.default_rng(seed)
    data, labels = make_training_set(X, rng)
    # filter_width is a minimum: a motif wider than the tuned width (CTCF's JASPAR
    # profile is 15 columns; the synthetic motifs are 10) gets filters as wide as itself.
    fw = width if filter_width is None else max(int(filter_width), width)
    if fw > X.shape[1]:
        raise ValueError("filter_width must not exceed the sequence length")
    model = build_model(fw, n_filters, both_strands)
    info = train(model, data, labels, rng, **train_kwargs)

    model.eval()
    with torch.no_grad():
        pos = torch.from_numpy(data[:len(X)])
        neg = torch.from_numpy(data[len(X):])
        act_pos = model.activations(pos).numpy()          # (N, F, m)
        act_neg = model.activations(neg).numpy()
    weights = model.out.weight.detach().numpy()[0]        # (F,)
    # The filter that best separates positives from negatives, weighted by how the output layer uses it.
    gain = weights * (act_pos.max(axis=2).mean(axis=0) - act_neg.max(axis=2).mean(axis=0))
    f = int(np.argmax(gain))
    prep = prepare(X, fw, both_strands=both_strands)      # windows in the same order as the activations
    counts = [filter_counts(act_pos[:, k, :], prep.win) for k in range(act_pos.shape[1])]
    t = trim_to_width(counts[f], width)
    pwm = counts_to_pwm(counts[f][:, t:t + width])
    merged, used = merge_filters(counts, gain, f)
    tm = trim_to_width(merged, width)
    acts = act_pos[:, f, :]
    peak = acts.max()
    best = acts.argmax(axis=1)
    cutoff = max(float(np.quantile(act_neg[:, f, :].max(axis=1), site_quantile)), 1e-12)

    def site(n, a):
        start, strand = prep.locate(a)
        # the motif occupies columns t..t+width-1 of the filter window, in motif orientation
        return (start + t, strand) if strand == "+" else (start + fw - t - width, strand)

    located = [site(n, a) if peak > 0 and acts[n, a] > cutoff else None
               for n, a in enumerate(best)]
    return {"pwm": pwm, "sites": [None if l is None else l[0] for l in located],
            "score": float(gain[f]),
            "extra": {"filter": f, "pwm_merged": counts_to_pwm(merged[:, tm:tm + width]),
                      "merged_filters": used, "filter_width": fw, "site_cutoff": cutoff,
                      "strands": [None if l is None else l[1] for l in located], **info}}
