"""Tests for the session 10 methodology changes (after the review)."""
import json

import numpy as np
import pytest

from motifbench import (find_motif, flatten_to_ic, generate_dataset, generate_realistic, get_pwm,
                        information_content, pwm_similarity, site_metrics, site_metrics_multi)
from motifbench.alphabet import encode_all, revcomp_pwm
from motifbench.background import fit_background, prepare, revcomp_X
from motifbench.metrics import align_sites_stranded

STRONG = "MA0841.2"   # NFE2, not palindromic


def test_uniform_background_scores_match_the_old_formula():
    X = encode_all(generate_dataset(get_pwm(STRONG), 5, seq_len=40, seed=1).sequences)
    prep = prepare(X, 10)
    assert np.allclose(prep.bgw, 10 * np.log(0.25))
    assert prep.win.shape == (5, 31, 10)


def test_order1_background_is_strand_symmetric_and_matches_its_input():
    ds = generate_realistic(get_pwm(STRONG), 300, frac_with_site=0.0, seed=2)
    X = encode_all(ds.sequences)
    a, b = fit_background(X, 1), fit_background(revcomp_X(X), 1)
    assert np.allclose(a.trans, b.trans) and np.allclose(a.base, b.base)
    assert a.trans[1, 2] < 0.5 * a.trans[1, 1]            # CpG depleted in the generator
    # window log-probabilities equal the sum of per-base terms (first base unconditioned)
    lp = a.position_logprob(X)
    w = a.window_logprob(X, 10)
    assert np.isclose(w[3, 7], np.log(a.base[X[3, 7]]) + lp[3, 8:17].sum())


def test_both_strand_windows_locate_reverse_sites():
    X = encode_all(["ACGTTTTTGGG"])
    prep = prepare(X, 4, both_strands=True)
    assert prep.win.shape[1] == 2 * 8
    # reverse-strand window 0 is the reverse complement of the last 4 bases
    assert prep.locate(8) == (7, "-")
    assert "".join("ACGT"[i] for i in prep.win[0, 8]) == "CCCA"


def test_realistic_generator_is_deterministic_and_plants_both_strands():
    pwm = get_pwm(STRONG)
    a = generate_realistic(pwm, 400, frac_with_site=0.5, seed=4)
    b = generate_realistic(pwm, 400, frac_with_site=0.5, seed=4)
    assert a.sequences == b.sequences and a.all_sites == b.all_sites
    carriers = [s for s in a.all_sites if s]
    assert len(carriers) == 200
    counts = np.bincount([len(s) for s in carriers])
    assert counts[1] > counts[2] > counts[3] > 0 and len(counts) == 4
    strands = [st for s in carriers for _, st in s]
    assert 0.4 < strands.count("-") / len(strands) < 0.6
    for s in carriers:                                      # non-overlapping
        starts = [p for p, _ in s]
        assert all(q - p >= 10 for p, q in zip(starts, starts[1:]))
    # the planted reverse-strand site reads as the motif on the reverse complement
    n, (pos, st) = next((i, s[0]) for i, s in enumerate(a.all_sites) if s and s[0][1] == "-")
    site = a.sequences[n][pos:pos + 10]
    rc = site[::-1].translate(str.maketrans("ACGT", "TGCA"))
    lo = np.log(pwm / 0.25)
    score_rc = lo["ACGT".index(rc[0]), 0] + sum(lo["ACGT".index(c), j] for j, c in enumerate(rc) if j)
    assert score_rc > 0


def test_flatten_to_ic_hits_the_target_and_keeps_the_consensus():
    pwm = get_pwm("MA0162.5")
    flat = flatten_to_ic(pwm, 8.0)
    assert abs(information_content(flat) - 8.0) < 0.01
    assert (flat.argmax(axis=0) == pwm.argmax(axis=0)).all()


def test_multi_site_metrics_reduce_to_single_site_metrics():
    pred = [3, None, 10, 50, None]
    true = [4, None, 20, None, 7]
    single = site_metrics(pred, true)
    multi = site_metrics_multi(pred, [[] if t is None else [t] for t in true])
    assert np.isclose(single["f1"], multi["f1"])
    # a hit on the second of two sites counts
    assert site_metrics_multi([30], [[4, 31]])["f1"] == 1.0


def test_offset_correction_follows_the_strand():
    assert align_sites_stranded([10, 10, None], ["+", "-", None], 2, "+") == [8, 12, None]
    assert align_sites_stranded([10], ["-"], 2, "-") == [8]


def test_em_with_both_strands_finds_reverse_strand_sites_and_combines_palindromes():
    pwm = get_pwm(STRONG)
    ds = generate_dataset(revcomp_pwm(pwm), 80, seq_len=120, frac_with_site=1.0, seed=5)
    res = find_motif(ds.sequences, 10, "em", seed=0, both_strands=True, background="order1",
                     n_candidates=10)
    assert pwm_similarity(res["pwm"], pwm)["score"] > 0.9
    assert site_metrics(res["sites"], ds.sites)["f1"] > 0.9
    cebpb = get_pwm("MA0466.4")                             # near-palindromic
    ds = generate_dataset(cebpb, 80, seq_len=120, frac_with_site=1.0, seed=6)
    res = find_motif(ds.sequences, 10, "em", seed=0, both_strands=True, n_candidates=10)
    assert site_metrics(res["sites"], ds.sites)["recall"] > 0.9


def test_gibbs_with_both_strands_and_markov_background():
    ds = generate_realistic(get_pwm(STRONG), 80, seq_len=120, frac_with_site=1.0, seed=7)
    res = find_motif(ds.sequences, 10, "gibbs", seed=0, both_strands=True, background="order1",
                     n_sweeps=60, burn_in=15)
    assert pwm_similarity(res["pwm"], ds.pwm)["score"] > 0.9
    assert site_metrics_multi(res["sites"], ds.planted())["f1"] > 0.8


def test_cnn_wide_filters_give_motif_width_readouts():
    pytest.importorskip("torch")
    ds = generate_realistic(get_pwm(STRONG), 120, seq_len=100, frac_with_site=1.0, seed=8)
    res = find_motif(ds.sequences, 10, "cnn", seed=0, both_strands=True, filter_width=16,
                     epochs=15, val_frac=0.0)
    assert res["pwm"].shape == (4, 10) and res["extra"]["pwm_merged"].shape == (4, 10)
    assert all(s is None or 0 <= s <= 90 for s in res["sites"])
    assert res["extra"]["epochs"] == 15 and not res["extra"]["early_stopped"]



def test_revised_grids_have_the_planned_sizes_and_unique_ids():
    from runner.grid import TUNING_SPACE, preset_jobs
    for name, n in (("main", 4320), ("pilot2", 216), ("tune", 768), ("bench", 48), ("encode", 900)):
        jobs = preset_jobs(name)
        assert len(jobs) == n and len({j["job_id"] for j in jobs}) == n
    assert all(len(space) == 8 for space in TUNING_SPACE.values())   # equal tuning budget
    tune_ids = {j["dataset"]["id"] for j in preset_jobs("tune")}
    main_ids = {j["dataset"]["id"] for j in preset_jobs("main")}
    assert not tune_ids & main_ids
    assert all(j["settings"]["both_strands"] for j in preset_jobs("pilot2"))


def test_choose_tuned_picks_the_best_mean_similarity(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "choose_tuned", Path(__file__).resolve().parent.parent / "scripts" / "choose_tuned.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    for c, sim in ((0, 0.5), (1, 0.9), (2, 0.902)):
        for r in range(3):
            rec = {"job_id": f"tune_x_r0{r}_em_c{c}_s0", "dataset_id": f"x{r}", "method": "em",
                   "similarity": sim, "f1_aligned": sim, "runtime_s": 10.0 - c}
            (tmp_path / f"{rec['job_id']}.json").write_text(json.dumps(rec))
    table, chosen = ct.choose(ct.summarise(tmp_path))
    assert chosen["em"] == ct.TUNING_SPACE["em"][2]
