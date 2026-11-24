"""
Session 9 leakage check — final_merged_4111 (4,087-image active training pool)
cross-checked against DUT (10,000 held-out, all splits).

Determines whether Session 9's reported DUT-test mAP50 = 0.438 was inflated by
contamination — i.e., did any S9 training images appear in DUT test as near-
duplicates (pHash hamming <=5)?

If yes:  0.438 was inflated; Session 11's 0.322 (on cleanly-separated training)
         is closer to the honest floor.
If no:   0.438 was honest; Session 11's 0.322 is a true regression from matched
         data.

Source layout (different from Session 11 trees):
  final_merged_4111/images/{train,val,test}/<file>.jpg
  final_merged_4111/labels/{train,val,test}/<file>.txt   (not used here)
  dut_anti_uav_yolo/{train,val,test}/images/<file>.jpg

DUT hashes are loaded from _phashes_cache.csv (computed during Session 11 work).
S9 hashes are computed fresh via multiprocessing.

Output:
  _audit_archive/session11_pretrain/_session9_vs_dut_leak_check.csv

pHash only — no model loading, no retraining.
"""

from __future__ import annotations

import os
import csv
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

S9_ROOT = PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "final_merged_4111"
DUT_ROOT = PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "dut_anti_uav_yolo"
CACHE = AUDIT_DIR / "_phashes_cache.csv"
OUT_CSV = AUDIT_DIR / "_session9_vs_dut_leak_check.csv"

HAM_THRESHOLD = 5
SPLITS = ("train", "val", "test")


def hash_one(args):
    split, p_str = args
    p = Path(p_str)
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im)
        return (split, p.name, int(str(h), 16), None)
    except Exception as e:
        return (split, p.name, None, str(e))


def popcount_u64(x_arr):
    x = x_arr - ((x_arr >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)


def main():
    print("=" * 70, flush=True)
    print("SESSION 9 vs DUT LEAKAGE CHECK", flush=True)
    print("=" * 70, flush=True)

    # ---- enumerate S9 jobs ----
    s9_jobs = []
    for split in SPLITS:
        d = S9_ROOT / "images" / split
        if not d.exists():
            print(f"  ERROR: missing {d}", flush=True)
            sys.exit(1)
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                s9_jobs.append((split, str(p)))
    print(f"\n  S9 images to hash: {len(s9_jobs)}", flush=True)
    s9_split_counts = Counter(j[0] for j in s9_jobs)
    for s, c in sorted(s9_split_counts.items()):
        print(f"    {s}: {c}", flush=True)

    # ---- load DUT hashes from cache ----
    print(f"\n  loading DUT hashes from cache: {CACHE}", flush=True)
    dut_recs = []  # list of (split, file, hash_int)
    with open(CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "dut":
                dut_recs.append((r["split"], r["file"], int(r["hash_hex"], 16)))
    dut_split_counts = Counter(r[0] for r in dut_recs)
    print(f"    DUT cached: {len(dut_recs)} hashes  ({dict(dut_split_counts)})", flush=True)
    if len(dut_recs) != 10000:
        print(f"  WARN: expected 10,000 DUT hashes, got {len(dut_recs)}", flush=True)

    # ---- hash S9 (multiprocessing) ----
    print(f"\n  hashing S9 (multiprocessing)...", flush=True)
    workers = max(1, mp.cpu_count() // 2)
    t0 = time.time()
    s9_recs = []  # list of (split, file, hash_int)
    fails = 0
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(hash_one, s9_jobs, chunksize=50), 1):
            split, fname, h, err = r
            if err is None:
                s9_recs.append((split, fname, h))
            else:
                fails += 1
            if i % 1000 == 0 or i == len(s9_jobs):
                rate = i / (time.time() - t0 + 1e-6)
                print(f"    [{i}/{len(s9_jobs)}]  ({rate:.0f} img/s, {time.time()-t0:.1f}s)", flush=True)
    print(f"  done.  successes={len(s9_recs)}  failures={fails}", flush=True)

    # ---- cross-pair check (vectorised) ----
    print(f"\n  cross-pair scan (S9 {len(s9_recs)} x DUT {len(dut_recs)} = {len(s9_recs)*len(dut_recs):,} pairs)...", flush=True)
    s9_h = np.array([r[2] for r in s9_recs], dtype=np.uint64)
    dut_h = np.array([r[2] for r in dut_recs], dtype=np.uint64)
    has_bc = hasattr(np, "bitwise_count")

    hits = []  # dicts
    t0 = time.time()
    for i in range(len(s9_h)):
        x = np.bitwise_xor(s9_h[i], dut_h)
        ham = np.bitwise_count(x).astype(np.int32) if has_bc else popcount_u64(x)
        close = np.where(ham <= HAM_THRESHOLD)[0]
        for j in close:
            jj = int(j)
            hits.append({
                "s9_split": s9_recs[i][0],
                "s9_file": s9_recs[i][1],
                "dut_split": dut_recs[jj][0],
                "dut_file": dut_recs[jj][1],
                "hamming": int(ham[jj]),
            })
    print(f"  done in {time.time()-t0:.1f}s.  total hits: {len(hits)}", flush=True)

    # ---- write CSV ----
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["s9_split", "s9_file", "dut_split", "dut_file", "hamming"])
        wr.writeheader()
        wr.writerows(hits)
    print(f"\n  wrote {OUT_CSV}", flush=True)

    # ---- summary ----
    n_total = len(hits)
    by_dut_split = Counter(h["dut_split"] for h in hits)
    by_hamming = Counter(h["hamming"] for h in hits)
    dut_test_hits = by_dut_split.get("test", 0)

    # also unique S9 files involved + unique DUT test files involved
    s9_files_involved = {h["s9_file"] for h in hits}
    dut_test_files_involved = {h["dut_file"] for h in hits if h["dut_split"] == "test"}

    print(f"\n{'='*70}", flush=True)
    print(f"SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  total flagged pairs (hamming <= {HAM_THRESHOLD}):  {n_total}", flush=True)
    print(f"  pairs by DUT split:", flush=True)
    for s in SPLITS:
        c = by_dut_split.get(s, 0)
        print(f"    DUT {s}: {c}", flush=True)
    print(f"  pairs by hamming:", flush=True)
    for h in sorted(by_hamming.keys()):
        print(f"    h={h}: {by_hamming[h]}", flush=True)
    print(f"  unique S9 files involved in any leak: {len(s9_files_involved)}", flush=True)
    print(f"  unique DUT test files leaked: {len(dut_test_files_involved)} / 2200 ({100*len(dut_test_files_involved)/2200:.2f}%)", flush=True)

    print(f"\n{'='*70}", flush=True)
    print(f"VERDICT", flush=True)
    print(f"{'='*70}", flush=True)
    if dut_test_hits == 0:
        print("CLEAN: zero Session-9-train leaks into DUT test. The 0.438 was honest;", flush=True)
        print("Session 11's 0.322 is a genuine regression from matched data.", flush=True)
    else:
        print(f"CONTAMINATED: {dut_test_hits} Session-9-train images leaked into DUT test (hamming <=5,", flush=True)
        print(f"covering {len(dut_test_files_involved)}/2200 = {100*len(dut_test_files_involved)/2200:.2f}% of DUT test).", flush=True)
        print(f"The 0.438 was inflated; Session 11's 0.322 is closer to the honest floor.", flush=True)


if __name__ == "__main__":
    main()
