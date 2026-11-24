"""
Halmstad leakage audit — IR and V kept separate.

Eight reports written to _audit_archive/session11_pretrain/:

  Within-dataset (all-pairs, since Halmstad has no train/val/test split):
    _halmstad_ir_within_leak_check.csv
    _halmstad_v_within_leak_check.csv

  Cross-dataset (per modality):
    _halmstad_ir_vs_det_fly_leak.csv
    _halmstad_ir_vs_tib_net_leak.csv
    _halmstad_ir_vs_dut_leak.csv      <-- CRITICAL (DUT is held-out eval)
    _halmstad_v_vs_det_fly_leak.csv
    _halmstad_v_vs_tib_net_leak.csv
    _halmstad_v_vs_dut_leak.csv       <-- CRITICAL

Hash method: imagehash.phash default (64-bit). Threshold hamming <= 5
(inclusive) to match Session-4 / Session-11 methodology.

Also writes _phashes_cache.csv with every image's hash for fast re-runs.

Multiprocessing pool: cpu_count // 2 workers (safe default, avoids saturating).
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

CACHE = AUDIT_DIR / "_phashes_cache.csv"

HAM_THRESHOLD = 5

# Each entry maps dataset name -> list of (root, [(split_name, images_dir), ...])
# For Halmstad we use the placeholder split "all".
SOURCES = {
    "halmstad_ir": [("all", PROJECT_ROOT / "datasets" / "halmstad_ir_yolo" / "all" / "images")],
    "halmstad_v":  [("all", PROJECT_ROOT / "datasets" / "halmstad_v_yolo"  / "all" / "images")],
    "det_fly": [
        ("train", PROJECT_ROOT / "datasets" / "det_fly_yolo" / "train" / "images"),
        ("val",   PROJECT_ROOT / "datasets" / "det_fly_yolo" / "val"   / "images"),
        ("test",  PROJECT_ROOT / "datasets" / "det_fly_yolo" / "test"  / "images"),
    ],
    "tib_net": [
        ("train", PROJECT_ROOT / "datasets" / "tib_net_yolo" / "train" / "images"),
        ("val",   PROJECT_ROOT / "datasets" / "tib_net_yolo" / "val"   / "images"),
        ("test",  PROJECT_ROOT / "datasets" / "tib_net_yolo" / "test"  / "images"),
    ],
    "dut": [
        ("train", PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "dut_anti_uav_yolo" / "train" / "images"),
        ("val",   PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "dut_anti_uav_yolo" / "val"   / "images"),
        ("test",  PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "dut_anti_uav_yolo" / "test"  / "images"),
    ],
}


def hash_one_path(args):
    """Worker function: take (dataset, split, abspath_str), return tuple."""
    dataset, split, p_str = args
    p = Path(p_str)
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im)
        return (dataset, split, p.name, int(str(h), 16), None)
    except Exception as e:
        return (dataset, split, p.name, None, str(e))


def enumerate_jobs():
    """Yield (dataset, split, abspath_str) for every image to hash."""
    for ds, splits in SOURCES.items():
        for split, img_dir in splits:
            if not img_dir.exists():
                print(f"  WARN: missing {img_dir}", flush=True)
                continue
            for p in sorted(img_dir.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    yield (ds, split, str(p))


def compute_hashes(workers=None):
    jobs = list(enumerate_jobs())
    total = len(jobs)
    if workers is None:
        workers = max(1, mp.cpu_count() // 2)
    print(f"[hash] {total} images, {workers} worker processes", flush=True)
    results = []
    fails = []
    t0 = time.time()
    chunksize = max(50, total // (workers * 20))
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(hash_one_path, jobs, chunksize=chunksize), 1):
            if r[3] is None:
                fails.append(r)
            else:
                results.append(r)
            if i % 2000 == 0 or i == total:
                rate = i / (time.time() - t0 + 1e-6)
                print(f"  [{i}/{total}]  ({rate:.0f} img/s, {(time.time()-t0):.1f}s elapsed)", flush=True)
    print(f"  done ({(time.time()-t0):.1f}s).  successes={len(results)}  failures={len(fails)}", flush=True)
    return results, fails


def save_cache(records, path: Path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "split", "file", "hash_hex"])
        for ds, split, fname, hv, _err in records:
            wr.writerow([ds, split, fname, f"{hv:016x}"])
    print(f"  cache: {path} ({len(records)} rows)", flush=True)


def hamming_le_vectorized(left_h: np.ndarray, right_h: np.ndarray, threshold: int = HAM_THRESHOLD):
    """For each left, return list of (left_idx, right_idx, ham) where ham <= threshold."""
    matches = []
    has_bc = hasattr(np, "bitwise_count")
    n_left = len(left_h)
    for i in range(n_left):
        x = np.bitwise_xor(left_h[i], right_h)
        if has_bc:
            ham = np.bitwise_count(x).astype(np.int32)
        else:
            x = x - ((x >> 1) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
            x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
            ham = ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)
        close = np.where(ham <= threshold)[0]
        for j in close:
            matches.append((i, int(j), int(ham[int(j)])))
    return matches


def by_dataset(records):
    """Return dict dataset -> list of (split, file, hash_int). Keeps insertion order."""
    out = {}
    for ds, split, fname, hv, _err in records:
        out.setdefault(ds, []).append((split, fname, hv))
    return out


def within_all_pairs(recs, threshold=HAM_THRESHOLD):
    """All-pairs within a dataset (used for halmstad which has no splits).
    Returns list of dicts (file_a, file_b, hamming) — sorted by ascending file_a then file_b.
    """
    h = np.array([r[2] for r in recs], dtype=np.uint64)
    n = len(h)
    hits = []
    has_bc = hasattr(np, "bitwise_count")
    for i in range(n):
        x = np.bitwise_xor(h[i], h[i+1:])
        if has_bc:
            ham = np.bitwise_count(x).astype(np.int32)
        else:
            x = x - ((x >> 1) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
            x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
            ham = ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)
        close = np.where(ham <= threshold)[0]
        for j in close:
            ji = int(j) + i + 1
            hits.append({
                "split_a": recs[i][0], "file_a": recs[i][1],
                "split_b": recs[ji][0], "file_b": recs[ji][1],
                "hamming": int(ham[int(j)]),
            })
    return hits


def cross_pairs(recs_left, recs_right, threshold=HAM_THRESHOLD):
    """All-pair cross check between two datasets."""
    h_left = np.array([r[2] for r in recs_left], dtype=np.uint64)
    h_right = np.array([r[2] for r in recs_right], dtype=np.uint64)
    raw = hamming_le_vectorized(h_left, h_right, threshold)
    out = []
    for i, j, ham in raw:
        out.append({
            "split_a": recs_left[i][0],  "file_a": recs_left[i][1],
            "split_b": recs_right[j][0], "file_b": recs_right[j][1],
            "hamming": ham,
        })
    return out


def write_pairs_csv(rows, path: Path, schema: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=schema)
        wr.writeheader()
        wr.writerows(rows)
    print(f"  wrote {path}  ({len(rows)} rows)", flush=True)


def main():
    print("=" * 70, flush=True)
    print("HALMSTAD LEAKAGE AUDIT (IR + V separate)", flush=True)
    print("=" * 70, flush=True)

    records, fails = compute_hashes()
    save_cache(records, CACHE)
    if fails:
        print(f"\n  WARN: {len(fails)} hash failures (first 5 shown):", flush=True)
        for f in fails[:5]:
            print(f"    {f}", flush=True)

    by_ds = by_dataset(records)
    for k, v in by_ds.items():
        print(f"  {k}: {len(v)} images", flush=True)

    schema = ["split_a", "file_a", "split_b", "file_b", "hamming"]

    summary_rows = []

    # ---------- within (Halmstad IR) ----------
    print("\n[within] halmstad_ir all-pairs...", flush=True)
    t0 = time.time()
    ir_recs = by_ds["halmstad_ir"]
    ir_within = within_all_pairs(ir_recs)
    write_pairs_csv(ir_within, AUDIT_DIR / "_halmstad_ir_within_leak_check.csv", schema)
    n_zero = sum(1 for r in ir_within if r["hamming"] == 0)
    invols = {r["file_a"] for r in ir_within} | {r["file_b"] for r in ir_within}
    print(f"  hits={len(ir_within)}  h=0: {n_zero}  involved: {len(invols)}/{len(ir_recs)} ({100*len(invols)/len(ir_recs):.1f}%)  ({(time.time()-t0):.1f}s)", flush=True)
    summary_rows.append({"check": "halmstad_ir within-dataset",
                         "left_n": len(ir_recs), "right_n": len(ir_recs),
                         "hits": len(ir_within), "h0_pairs": n_zero,
                         "involved_pct": f"{100*len(invols)/len(ir_recs):.1f}%"})

    # ---------- within (Halmstad V) ----------
    print("\n[within] halmstad_v all-pairs...", flush=True)
    t0 = time.time()
    v_recs = by_ds["halmstad_v"]
    v_within = within_all_pairs(v_recs)
    write_pairs_csv(v_within, AUDIT_DIR / "_halmstad_v_within_leak_check.csv", schema)
    n_zero = sum(1 for r in v_within if r["hamming"] == 0)
    invols = {r["file_a"] for r in v_within} | {r["file_b"] for r in v_within}
    print(f"  hits={len(v_within)}  h=0: {n_zero}  involved: {len(invols)}/{len(v_recs)} ({100*len(invols)/len(v_recs):.1f}%)  ({(time.time()-t0):.1f}s)", flush=True)
    summary_rows.append({"check": "halmstad_v within-dataset",
                         "left_n": len(v_recs), "right_n": len(v_recs),
                         "hits": len(v_within), "h0_pairs": n_zero,
                         "involved_pct": f"{100*len(invols)/len(v_recs):.1f}%"})

    # ---------- cross checks ----------
    def cross_run(left_name, right_name, filename):
        print(f"\n[cross] {left_name} x {right_name}", flush=True)
        t0 = time.time()
        L = by_ds[left_name]
        R = by_ds[right_name]
        hits = cross_pairs(L, R)
        write_pairs_csv(hits, AUDIT_DIR / filename, schema)
        h_zero = sum(1 for r in hits if r["hamming"] == 0)
        print(f"  hits={len(hits)}  h=0: {h_zero}  ({(time.time()-t0):.1f}s)", flush=True)
        summary_rows.append({
            "check": f"{left_name} x {right_name}",
            "left_n": len(L), "right_n": len(R),
            "hits": len(hits), "h0_pairs": h_zero,
            "involved_pct": "—",
        })
        return hits

    ir_v_dut = cross_run("halmstad_ir", "dut",     "_halmstad_ir_vs_dut_leak.csv")
    v_v_dut  = cross_run("halmstad_v",  "dut",     "_halmstad_v_vs_dut_leak.csv")
    cross_run("halmstad_ir", "det_fly", "_halmstad_ir_vs_det_fly_leak.csv")
    cross_run("halmstad_v",  "det_fly", "_halmstad_v_vs_det_fly_leak.csv")
    cross_run("halmstad_ir", "tib_net", "_halmstad_ir_vs_tib_net_leak.csv")
    cross_run("halmstad_v",  "tib_net", "_halmstad_v_vs_tib_net_leak.csv")

    # ---------- final summary ----------
    print("\n" + "=" * 70, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 70, flush=True)
    print(f"  {'check':<40s} {'left_n':>7s} {'right_n':>7s} {'hits':>9s} {'h=0':>7s} {'involved':>10s}", flush=True)
    for r in summary_rows:
        print(f"  {r['check']:<40s} {r['left_n']:>7d} {r['right_n']:>7d} {r['hits']:>9d} {r['h0_pairs']:>7d} {r['involved_pct']:>10s}", flush=True)

    ir_dut_blocker = len(ir_v_dut) > 0
    v_dut_blocker = len(v_v_dut) > 0
    print()
    if ir_dut_blocker or v_dut_blocker:
        print(f"  !! DUT LEAKAGE PRESENT: IR={len(ir_v_dut)} V={len(v_v_dut)}  -- review CSVs before training", flush=True)
    else:
        print("  DUT cross-leak: 0 hits in both IR and V (clean).", flush=True)


if __name__ == "__main__":
    main()
