"""Download real binding-site sequences from ENCODE and UCSC into data/encode/.

  python scripts/fetch_encode.py              # all five proteins
  python scripts/fetch_encode.py CTCF ATF3    # only these

Safe to stop and restart: downloaded DNA is cached in data/encode_cache.json and
finished proteins are skipped.
"""
import argparse
import datetime
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

try:    # check certificates the way Windows does (python -m pip install truststore)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "encode"
CACHE_FILE = ROOT / "data" / "encode_cache.json"
ENCODE = "https://www.encodeproject.org"
UCSC = "https://api.genome.ucsc.edu/getData/sequence"
FACTORS = ("CTCF", "CEBPB", "EGR1", "GABPA", "ATF3")
CELLS = ("K562", "HepG2")
N_TRAIN, N_TEST, SEQ_LEN = 1000, 200, 100
SHUFFLE_SEED = 11
PAUSE = 0.1


def http_get(url: str, tries: int = 5) -> bytes:
    """GET with a pause between requests and retries. A 404 is raised at once."""
    for attempt in range(tries):
        time.sleep(PAUSE)
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json, */*"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 404 or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(2 ** attempt)


def search(**params) -> list:
    url = f"{ENCODE}/search/?{urllib.parse.urlencode({**params, 'format': 'json', 'limit': 'all'})}"
    try:
        return json.loads(http_get(url))["@graph"]
    except urllib.error.HTTPError as err:
        if err.code == 404:          # ENCODE answers 404 when nothing matches
            return []
        raise


def parse_peaks(text: str) -> list:
    """narrowPeak text -> [(chrom, centre)], strongest first, with no two within SEQ_LEN."""
    rows = []
    for line in text.splitlines():
        col = line.split("\t")
        if len(col) < 10 or col[0] == "chrM" or "_" in col[0]:
            continue
        rows.append((float(col[6]), col[0], int(col[1]) + int(col[9])))
    rows.sort(key=lambda r: (-r[0], r[1], r[2]))
    kept, near = [], {}
    for _, chrom, centre in rows:
        # overlapping windows would put the same DNA in both train and test
        b = centre // SEQ_LEN
        if any(abs(centre - c) < SEQ_LEN for k in (b - 1, b, b + 1) for c in near.get((chrom, k), [])):
            continue
        near.setdefault((chrom, b), []).append(centre)
        kept.append((chrom, centre))
    return kept


def find_peaks(factor: str):
    """First experiment (K562, then HepG2) with enough peaks. Untreated, unmodified cells first."""
    needed = N_TRAIN + N_TEST
    for cell in CELLS:
        experiments = search(type="Experiment", assay_title="TF ChIP-seq", status="released",
                             **{"target.label": factor, "biosample_ontology.term_name": cell})
        experiments.sort(key=lambda e: (e.get("biosample_summary") != f"Homo sapiens {cell}",
                                        e["accession"]))
        for exp in experiments:
            files = search(type="File", dataset=exp["@id"], assembly="GRCh38", file_format="bed",
                           output_type="optimal IDR thresholded peaks", status="released")
            files.sort(key=lambda f: (not f.get("preferred_default", False), f["accession"]))
            if not files:
                continue
            raw = http_get(ENCODE + files[0]["href"])
            peaks = parse_peaks(gzip.decompress(raw).decode())
            if len(peaks) >= needed:
                info = {"experiment": exp["accession"], "file": files[0]["accession"],
                        "cell_line": cell, "biosample": exp.get("biosample_summary"),
                        "usable_peaks": len(peaks)}
                return info, peaks
            print(f"  {exp['accession']} ({cell}): only {len(peaks)} peaks, trying the next one")
    raise SystemExit(f"{factor}: no experiment in {CELLS} has {needed} usable peaks")


def fetch_dna(chrom: str, centre: int, cache: dict) -> str:
    start = centre - SEQ_LEN // 2
    key = f"{chrom}:{start}"
    if key not in cache:
        url = f"{UCSC}?genome=hg38;chrom={chrom};start={start};end={start + SEQ_LEN}"
        cache[key] = json.loads(http_get(url))["dna"].upper()   # repeats come back in lowercase
    return cache[key]


def fetch_factor(factor: str, cache: dict) -> dict:
    info, peaks = find_peaks(factor)
    print(f"  using {info['experiment']} / {info['file']} ({info['cell_line']})")
    seqs, needed = [], N_TRAIN + N_TEST
    for chrom, centre in peaks:                       # go further down if some are skipped
        if centre < SEQ_LEN // 2:
            continue
        s = fetch_dna(chrom, centre, cache)
        if len(s) == SEQ_LEN and set(s) <= set("ACGT"):
            seqs.append(s)
            if len(seqs) % 100 == 0:
                print(f"  {len(seqs)}/{needed}")
                CACHE_FILE.write_text(json.dumps(cache))
            if len(seqs) == needed:
                break
    if len(seqs) < needed:
        raise SystemExit(f"{factor}: only {len(seqs)} clean sequences")
    order = np.random.default_rng(SHUFFLE_SEED).permutation(needed)
    seqs = [seqs[i] for i in order]
    return {"factor": factor, **info, "genome": "hg38",
            "date": datetime.date.today().isoformat(), "shuffle_seed": SHUFFLE_SEED,
            "train": seqs[:N_TRAIN], "test": seqs[N_TRAIN:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("factors", nargs="*", default=list(FACTORS))
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    for factor in args.factors:
        out = OUT_DIR / f"{factor}.json"
        if out.exists():
            print(f"{factor}: already done")
            continue
        print(f"{factor}:")
        try:
            record = fetch_factor(factor, cache)
        finally:
            CACHE_FILE.write_text(json.dumps(cache))
        out.write_text(json.dumps(record, indent=1))
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()