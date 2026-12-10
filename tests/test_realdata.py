import json

import numpy as np
import pytest

from motifbench import realdata


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)

    def seqs(n):
        return ["".join(rng.choice(list("ACGT"), 100)) for _ in range(n)]

    test = [s[:40] + "TGACTCA" + s[47:] for s in seqs(30)]
    (tmp_path / "FAKE.json").write_text(json.dumps({"train": seqs(100), "test": test}))
    monkeypatch.setattr(realdata, "DATA_DIR", tmp_path)


def slow_best(seq, pwm):
    p = np.clip(pwm, realdata.MIN_PROB, None)
    p = p / p.sum(axis=0)
    comp = str.maketrans("ACGT", "TGCA")
    width = p.shape[1]
    return max(sum(np.log(p["ACGT".index(b), j] / 0.25) for j, b in enumerate(s[i:i + width]))
               for s in (seq, seq.translate(comp)[::-1])
               for i in range(len(s) - width + 1))


def test_auroc_matches_slow_version(fake_data):
    pwm = np.random.default_rng(2).dirichlet(np.ones(4) * 0.3, size=7).T
    real, shuffled = realdata.real_and_shuffled("FAKE")
    pos = [slow_best(s, pwm) for s in real]
    neg = [slow_best(s, pwm) for s in shuffled]
    slow = np.mean([1.0 if a > b + 1e-9 else 0.5 if abs(a - b) <= 1e-9 else 0.0
                    for a in pos for b in neg])
    assert realdata.discrimination("FAKE", pwm) == pytest.approx(slow, abs=1e-3)


def test_planted_site_is_found_on_either_strand(fake_data):
    pwm = np.array([[b == x for x in "TGACTCA"] for b in "ACGT"], dtype=float)
    assert realdata.discrimination("FAKE", pwm) > 0.9
    assert realdata.discrimination("FAKE", pwm[::-1, ::-1]) > 0.9


def test_same_seed_same_sequences(fake_data):
    a = realdata.sample_peaks("FAKE", 50, seed=3)
    assert a == realdata.sample_peaks("FAKE", 50, seed=3)
    assert a != realdata.sample_peaks("FAKE", 50, seed=4)
    assert len(set(a)) == 50


@pytest.mark.parametrize("factor", ["CTCF", "CEBPB", "EGR1", "GABPA", "ATF3"])
def test_downloaded_files(factor):
    path = realdata.DATA_DIR / f"{factor}.json"
    if not path.exists():
        pytest.skip("not downloaded yet")
    d = json.loads(path.read_text())
    assert (len(d["train"]), len(d["test"])) == (1000, 200)
    assert all(len(s) == 100 and set(s) <= set("ACGT") for s in d["train"] + d["test"])
