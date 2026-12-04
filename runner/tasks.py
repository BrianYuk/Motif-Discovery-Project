import hashlib
import json
import time

import numpy as np

from motifbench import (find_motif, flatten_to_ic, generate_dataset, generate_realistic, get_pwm,
                        information_content, pwm_similarity, site_metrics_multi)
from motifbench.metrics import align_sites_stranded

ROUND = 6   # results are rounded before hashing so tiny float noise does not count as a difference
VLOW_BITS = 8.0   # information content of the "vlow" strength level (flattened low-IC profiles)


def _r(x):
    return round(float(x), ROUND)


def _run_test_job(job: dict) -> dict:
    if job["method"] == "crash":
        raise RuntimeError(f"test job {job['job_id']} crashed its worker on purpose")
    t0 = time.perf_counter()
    time.sleep(job["settings"].get("seconds", 1.0))
    deterministic = {"job_id": job["job_id"], "method": "sleep"}
    return {**deterministic, "result_hash": result_hash(deterministic),
            "runtime_s": time.perf_counter() - t0}


def make_test_job(job_id: str, method: str = "sleep", seconds: float = 1.0) -> dict:
    return {"job_id": job_id, "method": method, "settings": {"seconds": seconds}}


def planted_pwm(d: dict) -> np.ndarray:
    pwm = get_pwm(d["profile"])
    if d.get("strength") == "vlow":
        pwm = flatten_to_ic(pwm, VLOW_BITS)
    return pwm


def build_dataset(d: dict):
    """Rebuild a job's dataset from its description (deterministic from its seed)."""
    pwm = planted_pwm(d)
    gen = generate_realistic if d.get("generator", "zoops") == "realistic" else generate_dataset
    return gen(pwm, d["n_seqs"], seq_len=d["seq_len"], frac_with_site=d["frac_with_site"],
               seed=d["seed"])


def score(found: dict, ds) -> dict:
    """Similarity and site metrics of one found motif against its dataset."""
    planted = ds.pwm
    sim = pwm_similarity(found["pwm"], planted)
    truth = ds.planted()
    strands = found.get("extra", {}).get("strands")
    sites = site_metrics_multi(found["sites"], truth)
    aligned = site_metrics_multi(
        align_sites_stranded(found["sites"], strands, sim["offset"], sim["strand"]), truth)
    out = {"similarity": _r(sim["score"]), "offset": sim["offset"], "strand": sim["strand"],
           "precision": _r(sites["precision"]), "recall": _r(sites["recall"]), "f1": _r(sites["f1"]),
           "f1_aligned": _r(aligned["f1"])}
    merged = found.get("extra", {}).get("pwm_merged")
    if merged is not None:
        out["similarity_merged"] = _r(pwm_similarity(merged, planted)["score"])
    return out


def run_encode_job(job: dict) -> dict:
    from motifbench.realdata import discrimination, sample_peaks
    d = job["dataset"]
    seqs = sample_peaks(d["factor"], d["n_seqs"], d["seed"])
    jaspar = get_pwm(d["profile"])
    t0 = time.perf_counter()
    found = find_motif(seqs, jaspar.shape[1], job["method"], seed=job["seed"], **job["settings"])
    runtime = time.perf_counter() - t0
    extra = found.get("extra", {})
    deterministic = {
        "job_id": job["job_id"], "method": job["method"], "dataset_id": d["id"],
        "profile": d["profile"], "factor": d["factor"], "generator": "encode",
        "pwm": [[_r(x) for x in row] for row in np.asarray(found["pwm"])],
        "score": _r(found["score"]),
        "similarity": _r(pwm_similarity(found["pwm"], jaspar)["score"]),
        "auroc": _r(discrimination(d["factor"], found["pwm"])),
        "auroc_jaspar": _r(discrimination(d["factor"], jaspar)),
        "found_ic": _r(information_content(found["pwm"])),
    }
    if extra.get("pwm_merged") is not None:
        deterministic["similarity_merged"] = _r(pwm_similarity(extra["pwm_merged"], jaspar)["score"])
        deterministic["auroc_merged"] = _r(discrimination(d["factor"], extra["pwm_merged"]))
    if "epochs" in extra:
        deterministic["epochs"] = extra["epochs"]
    return {**deterministic, "result_hash": result_hash(deterministic), "runtime_s": runtime}


def run_job(job: dict) -> dict:
    if job["method"] in ("sleep", "crash"):
        return _run_test_job(job)
    if job["dataset"].get("generator") == "encode":
        return run_encode_job(job)
    d = job["dataset"]
    ds = build_dataset(d)
    t0 = time.perf_counter()
    found = find_motif(ds.sequences, ds.width, job["method"], seed=job["seed"], **job["settings"])
    runtime = time.perf_counter() - t0
    extra = found.get("extra", {})
    deterministic = {
        "job_id": job["job_id"],
        "method": job["method"],
        "dataset_id": d["id"],
        "profile": d["profile"],
        "generator": d.get("generator", "zoops"),
        "strength": d.get("strength"),
        "pwm": [[_r(x) for x in row] for row in np.asarray(found["pwm"])],
        "sites": found["sites"],
        "score": _r(found["score"]),
        **score(found, ds),
        "planted_ic": _r(information_content(ds.pwm)),
        "found_ic": _r(information_content(found["pwm"])),
    }
    if "epochs" in extra:
        deterministic["epochs"] = extra["epochs"]
        deterministic["early_stopped"] = bool(extra.get("early_stopped", False))
    return {
        **deterministic,
        "result_hash": result_hash(deterministic),
        "runtime_s": runtime,          # not hashed: it depends on the machine and its load
    }


def result_hash(record: dict) -> str:
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
