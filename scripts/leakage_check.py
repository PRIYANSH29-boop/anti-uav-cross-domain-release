"""
Three leakage checks (pHash, hamming <= 5) using Session-4 methodology:

  1. WITHIN-dataset cross-split  — Det-Fly internal, TIB-Net internal
  2. CROSS-dataset                — Det-Fly vs TIB-Net
  3. DUT leakage (CRITICAL)       — (Det-Fly ∪ TIB-Net) vs DUT held-out

Outputs:
  _audit_archive/session11_pretrain/_within_leak_check.csv
  _audit_archive/session11_pretrain/_cross_dataset_leak_check.csv
  _audit_archive/session11_pretrain/_dut_leak_check.csv

Halts with non-zero exit if any DUT leakage is found.

pHash: default size 8 (64-bit). Threshold inclusive ≤5 (matches Session 4).
"""

from __future__ import annotations

import os
import csv
import sys
import time
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

WITHIN_CSV = AUDIT_DIR / "_within_leak_check.csv"
CROSS_CSV = AUDIT_DIR / "_cross_dataset_leak_check.csv"
DUT_CSV = AUDIT_DIR / "_dut_leak_check.csv"

# Per-dataset image root layout. Splits live in {root}/{split}/images/
SOURCES = {
    "det_fly": PROJECT_ROOT / "datasets" / "det_fly_yolo",
    "tib_net": PROJECT_ROOT / "datasets" / "tib_net_yolo",
    "dut": PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "dut_anti_uav_yolo",
}
SPLITS = ("train", "val", "test")
HAM_THRESHOLD = 5


def hash_one(img_path: Path) -> int:
    """Open image, return pHash as uint64 int."""
    with Image.open(img_path) as im:
        h = imagehash.phash(im)  # default hash_size=8 → 64 bits
    # imagehash stores as 8x8 boolean array; str(h) is hex of length 16
    return int(str(h), 16)


def collect_hashes(name: str, root: Path):
    """Walk root/{split}/images/*.jpg, return list of dicts with hash + metadata."""
    rows = []
    for split in SPLITS:
        img_dir = root / split / "images"
        if not img_dir.exists():
            print(f"  WARN: {img_dir} missing for {name}/{split}")
            continue
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        print(f"  {name}/{split}: {len(files)} images to hash")
        t0 = time.time()
        for i, p in enumerate(files, 1):
            try:
                h = hash_one(p)
            except Exception as e:
                print(f"    WARN: hash failed for {p}: {e}")
                continue
            rows.append({
                "dataset": name,
                "split": split,
                "file": p.name,
                "hash": h,
            })
            if i % 2000 == 0 or i == len(files):
                rate = i / (time.time() - t0 + 1e-6)
                print(f"    [{i}/{len(files)}]  ({rate:.0f} img/s)")
    return rows


def hamming_le_pairs(left_h: np.ndarray, right_h: np.ndarray,
                     left_meta: list, right_meta: list,
                     threshold: int = HAM_THRESHOLD,
                     skip_identity: bool = False):
    """Vectorised pairwise hamming on uint64. Return list of (left_meta, right_meta, hamming).

    For very large right arrays this iterates left-by-left to keep memory bounded.
    """
    matches = []
    # numpy 2.x: np.bitwise_count returns count of bits set, per element
    has_bc = hasattr(np, "bitwise_count")
    n_left = len(left_h)
    for i in range(n_left):
        if i % 1000 == 0 and i > 0:
            print(f"    pair-scan progress: {i}/{n_left}")
        x = np.bitwise_xor(left_h[i], right_h)
        if has_bc:
            ham = np.bitwise_count(x).astype(np.int32)
        else:
            # fallback SWAR popcount for uint64
            x = x - ((x >> 1) & np.uint64(0x5555555555555555))
            x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
            x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
            ham = ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)
        close_idx = np.where(ham <= threshold)[0]
        for j in close_idx:
            if skip_identity and left_meta[i] is right_meta[j]:
                continue
            matches.append((left_meta[i], right_meta[int(j)], int(ham[int(j)])))
    return matches


def main():
    print("=" * 70)
    print("LEAKAGE CHECK — phash, hamming<=5")
    print("=" * 70)

    # --------------------------------------------------------------- hashing
    print("\n[1/4] Computing pHash for all images...")
    all_records = []
    for name, root in SOURCES.items():
        recs = collect_hashes(name, root)
        all_records.extend(recs)
    print(f"\n  total hashed: {len(all_records)} images")

    # split records into per-dataset views
    by_ds = {}
    for r in all_records:
        by_ds.setdefault(r["dataset"], []).append(r)
    for k, v in by_ds.items():
        print(f"    {k}: {len(v)} ({sum(1 for r in v if r['split']=='train')}/{sum(1 for r in v if r['split']=='val')}/{sum(1 for r in v if r['split']=='test')})")

    # --------------------------------------------------------------- check 1: within-dataset
    print("\n[2/4] Within-dataset cross-split check...")
    within_hits = []
    for ds in ("det_fly", "tib_net"):
        recs = by_ds[ds]
        by_split = {s: [r for r in recs if r["split"] == s] for s in SPLITS}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            la = by_split[a]
            lb = by_split[b]
            if not la or not lb:
                continue
            ha = np.array([r["hash"] for r in la], dtype=np.uint64)
            hb = np.array([r["hash"] for r in lb], dtype=np.uint64)
            print(f"  {ds}: {a} ({len(la)}) x {b} ({len(lb)})  =  {len(la)*len(lb):,} pairs")
            t0 = time.time()
            hits = hamming_le_pairs(ha, hb, la, lb)
            print(f"    hits: {len(hits)}  ({time.time()-t0:.1f}s)")
            for left, right, ham in hits:
                within_hits.append({
                    "dataset": ds,
                    "split_a": left["split"], "file_a": left["file"],
                    "split_b": right["split"], "file_b": right["file"],
                    "hamming": ham,
                })

    # --------------------------------------------------------------- check 2: cross-dataset
    print("\n[3/4] Cross-dataset check (Det-Fly vs TIB-Net)...")
    df = by_ds["det_fly"]
    tn = by_ds["tib_net"]
    h_df = np.array([r["hash"] for r in df], dtype=np.uint64)
    h_tn = np.array([r["hash"] for r in tn], dtype=np.uint64)
    print(f"  {len(df)} x {len(tn)} = {len(df)*len(tn):,} pairs")
    t0 = time.time()
    cross_hits_raw = hamming_le_pairs(h_df, h_tn, df, tn)
    cross_hits = [{
        "dataset_a": l["dataset"], "split_a": l["split"], "file_a": l["file"],
        "dataset_b": r["dataset"], "split_b": r["split"], "file_b": r["file"],
        "hamming": ham,
    } for (l, r, ham) in cross_hits_raw]
    print(f"    hits: {len(cross_hits)}  ({time.time()-t0:.1f}s)")

    # --------------------------------------------------------------- check 3: DUT leakage (CRITICAL)
    print("\n[4/4] DUT leakage check (CRITICAL — must be 0)...")
    train_pool = by_ds["det_fly"] + by_ds["tib_net"]
    dut = by_ds["dut"]
    h_train = np.array([r["hash"] for r in train_pool], dtype=np.uint64)
    h_dut = np.array([r["hash"] for r in dut], dtype=np.uint64)
    print(f"  (Det-Fly + TIB-Net) {len(train_pool)} x DUT {len(dut)} = {len(train_pool)*len(dut):,} pairs")
    t0 = time.time()
    dut_hits_raw = hamming_le_pairs(h_train, h_dut, train_pool, dut)
    dut_hits = [{
        "training_dataset": l["dataset"], "training_split": l["split"], "training_file": l["file"],
        "dut_split": r["split"], "dut_file": r["file"],
        "hamming": ham,
    } for (l, r, ham) in dut_hits_raw]
    print(f"    hits: {len(dut_hits)}  ({time.time()-t0:.1f}s)")

    # --------------------------------------------------------------- write CSVs
    print("\n[csv] writing reports...")
    with open(WITHIN_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["dataset", "split_a", "file_a", "split_b", "file_b", "hamming"])
        wr.writeheader()
        wr.writerows(within_hits)
    print(f"  wrote {WITHIN_CSV}  ({len(within_hits)} rows)")

    with open(CROSS_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["dataset_a", "split_a", "file_a", "dataset_b", "split_b", "file_b", "hamming"])
        wr.writeheader()
        wr.writerows(cross_hits)
    print(f"  wrote {CROSS_CSV}  ({len(cross_hits)} rows)")

    with open(DUT_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["training_dataset", "training_split", "training_file", "dut_split", "dut_file", "hamming"])
        wr.writeheader()
        wr.writerows(dut_hits)
    print(f"  wrote {DUT_CSV}  ({len(dut_hits)} rows)")

    # --------------------------------------------------------------- summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Within-dataset hits (cross-split):  {len(within_hits)}")
    df_within = sum(1 for h in within_hits if h["dataset"] == "det_fly")
    tn_within = sum(1 for h in within_hits if h["dataset"] == "tib_net")
    print(f"    det_fly: {df_within}")
    print(f"    tib_net: {tn_within}")
    print(f"  Cross-dataset hits (Det-Fly vs TIB-Net): {len(cross_hits)}")
    print(f"  DUT leakage hits (CRITICAL):             {len(dut_hits)}")
    print()

    if dut_hits:
        print("!!! DUT LEAKAGE DETECTED — HALTING !!!")
        print("    See", DUT_CSV)
        sys.exit(2)
    else:
        print("DUT leakage clean (0 hits). Safe to proceed.")


if __name__ == "__main__":
    main()
