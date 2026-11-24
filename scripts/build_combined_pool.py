"""
Build a combined training pool by merging:

  Pool A — Session-9 original deduped:  datasets/final_4087_deduped_yolo/
                                         (3,360 imgs, single-class drone, cluster-split, residual=0)
  Pool B — Session-11 merged RGB:        datasets/merged_rgb_yolo/
                                         (2,434 imgs, det_fly+tib_net+halmstad_v, residual=0)

Two leakage guards run BEFORE merging:

  Step 1a — CROSS-POOL: pHash every Pool A image against every Pool B image. For
            any pair with hamming<=5, drop the Pool B side (keep Pool A). This
            prevents within-combined cross-split leaks because each pool was
            already internally cross-split clean.

  Step 1b — COMBINED vs DUT: for every retained image (Pool A + Pool B-minus-1a),
            check pHash against ALL DUT splits. Drop any training image with a
            DUT hit (any DUT split). Track DUT-test hits explicitly — must end
            at 0 after dropping.

Step 2 — concatenate splits with provenance prefixes:
  Pool A files become 'orig__{existing_name}'
  Pool B files keep their existing source prefix (det_fly__/tib_net__/halmstad_v__)
  Each pool's existing train/val/test split is preserved (no reshuffle).

Output:
  datasets/combined_orig_plus_merged_yolo/{train,val,test}/{images,labels}/  + data.yaml
  _audit_archive/session11_pretrain/_merged_combined_leak_check.csv
  _audit_archive/session11_pretrain/_combined_pool_summary.md
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
CACHE = AUDIT_DIR / "_phashes_cache.csv"

POOL_A_ROOT = PROJECT_ROOT / "datasets" / "final_4087_deduped_yolo"      # original deduped
POOL_B_ROOT = PROJECT_ROOT / "datasets" / "merged_rgb_yolo"              # session 11 merged
OUT_ROOT   = PROJECT_ROOT / "datasets" / "combined_orig_plus_merged_yolo"

LEAK_CSV    = AUDIT_DIR / "_merged_combined_leak_check.csv"
SUMMARY_MD  = AUDIT_DIR / "_combined_pool_summary.md"

HAM_THRESHOLD = 5
SPLITS = ("train", "val", "test")
DRONE_CLASS = 0


def hash_one(args):
    pool, split, p_str = args
    p = Path(p_str)
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im)
        return (pool, split, p.name, int(str(h), 16), None)
    except Exception as e:
        return (pool, split, p.name, None, str(e))


def popcount_u64(x_arr):
    x = x_arr - ((x_arr >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)


def hamming_pairs(left_h, right_h, threshold=HAM_THRESHOLD):
    """Vectorised: returns list of (left_idx, right_idx, ham) where ham<=threshold."""
    has_bc = hasattr(np, "bitwise_count")
    matches = []
    n_left = len(left_h)
    for i in range(n_left):
        x = np.bitwise_xor(left_h[i], right_h)
        ham = np.bitwise_count(x).astype(np.int32) if has_bc else popcount_u64(x)
        close = np.where(ham <= threshold)[0]
        for j in close:
            matches.append((i, int(j), int(ham[int(j)])))
    return matches


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def collect_pool_jobs(pool_name, root):
    jobs = []
    for split in SPLITS:
        d = root / split / "images"
        if not d.exists():
            print(f"  WARN: {d} missing", flush=True)
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                jobs.append((pool_name, split, str(p)))
    return jobs


def main():
    print("=" * 70, flush=True)
    print("BUILD COMBINED POOL  (S9-orig-deduped + S11-merged_rgb)", flush=True)
    print("=" * 70, flush=True)

    # ----- 1. enumerate + hash both pools -----
    jobs_a = collect_pool_jobs("A", POOL_A_ROOT)
    jobs_b = collect_pool_jobs("B", POOL_B_ROOT)
    print(f"\n  Pool A (orig deduped): {len(jobs_a)} images", flush=True)
    print(f"  Pool B (merged_rgb):   {len(jobs_b)} images", flush=True)

    all_jobs = jobs_a + jobs_b
    print(f"\n[hash] {len(all_jobs)} images via multiprocessing...", flush=True)
    workers = max(1, mp.cpu_count() // 2)
    t0 = time.time()
    records = []
    fails = 0
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(hash_one, all_jobs, chunksize=50), 1):
            poolname, split, fname, hv, err = r
            if err is None:
                records.append((poolname, split, fname, hv))
            else:
                fails += 1
            if i % 2000 == 0 or i == len(all_jobs):
                rate = i / (time.time() - t0 + 1e-6)
                print(f"  [{i}/{len(all_jobs)}]  ({rate:.0f} img/s, {time.time()-t0:.1f}s)", flush=True)
    print(f"  done.  successes={len(records)}  failures={fails}", flush=True)

    # split by pool
    A = [r for r in records if r[0] == "A"]
    B = [r for r in records if r[0] == "B"]
    print(f"\n  hashed Pool A: {len(A)}  hashed Pool B: {len(B)}", flush=True)

    # load DUT hashes from cache
    print(f"\n  loading DUT hashes from {CACHE}", flush=True)
    dut_recs = []
    with open(CACHE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "dut":
                dut_recs.append((r["split"], r["file"], int(r["hash_hex"], 16)))
    print(f"  DUT cached: {len(dut_recs)} hashes", flush=True)

    # ----- 2. Step 1a: cross-pool leak guard -----
    print(f"\n[1a] cross-pool A x B (Pool A {len(A)} x Pool B {len(B)})", flush=True)
    h_a = np.array([r[3] for r in A], dtype=np.uint64)
    h_b = np.array([r[3] for r in B], dtype=np.uint64)
    t0 = time.time()
    ab_hits_raw = hamming_pairs(h_a, h_b)
    ab_hits = [{
        "kind": "cross_pool",
        "side_a_pool": "orig",   "side_a_split": A[i][1], "side_a_file": A[i][2],
        "side_b_pool": "merged", "side_b_split": B[j][1], "side_b_file": B[j][2],
        "hamming": ham,
    } for (i, j, ham) in ab_hits_raw]
    print(f"  hits: {len(ab_hits)} ({time.time()-t0:.1f}s)", flush=True)

    # Drop merged-side
    merged_to_drop = {(h["side_b_split"], h["side_b_file"]) for h in ab_hits}
    print(f"  merged-side files flagged for drop: {len(merged_to_drop)}  (unique)", flush=True)

    # ----- 3. Build combined records (after 1a removal) -----
    combined = []
    # Pool A: keep all
    for poolname, split, fname, hv in A:
        combined.append(("orig", split, fname, hv))
    # Pool B: drop those in merged_to_drop
    for poolname, split, fname, hv in B:
        if (split, fname) in merged_to_drop:
            continue
        combined.append(("merged", split, fname, hv))
    print(f"\n  combined post-1a: {len(combined)} images", flush=True)

    # ----- 4. Step 1b: combined vs DUT -----
    print(f"\n[1b] combined ({len(combined)}) x DUT ({len(dut_recs)})", flush=True)
    h_combined = np.array([r[3] for r in combined], dtype=np.uint64)
    h_dut = np.array([r[2] for r in dut_recs], dtype=np.uint64)
    t0 = time.time()
    dut_hits_raw = hamming_pairs(h_combined, h_dut)
    dut_hits = []
    train_to_drop = set()  # (pool, split, fname)
    for i, j, ham in dut_hits_raw:
        rec = combined[i]
        d = dut_recs[j]
        dut_hits.append({
            "kind": "combined_vs_dut",
            "side_a_pool": rec[0], "side_a_split": rec[1], "side_a_file": rec[2],
            "side_b_pool": "dut",  "side_b_split": d[0],   "side_b_file": d[1],
            "hamming": ham,
        })
        train_to_drop.add((rec[0], rec[1], rec[2]))
    dut_split_hit_count = Counter(h["side_b_split"] for h in dut_hits)
    print(f"  total hits: {len(dut_hits)}  ({time.time()-t0:.1f}s)", flush=True)
    print(f"  by DUT split: {dict(dut_split_hit_count)}", flush=True)
    print(f"  unique combined files flagged for drop: {len(train_to_drop)}", flush=True)

    # ----- 5. Final retained set -----
    final_records = [r for r in combined if (r[0], r[1], r[2]) not in train_to_drop]
    by_src_split = Counter((r[0], r[1]) for r in final_records)
    print(f"\n  final retained: {len(final_records)} images", flush=True)

    # ----- 6. Write leak CSV -----
    with open(LEAK_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["kind","side_a_pool","side_a_split","side_a_file",
                                             "side_b_pool","side_b_split","side_b_file","hamming"])
        wr.writeheader()
        wr.writerows(ab_hits + dut_hits)
    print(f"\n  wrote {LEAK_CSV}  ({len(ab_hits)+len(dut_hits)} rows)", flush=True)

    # ----- 7. Build combined dataset on disk -----
    print(f"\n[build] writing {OUT_ROOT}", flush=True)
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    for split in SPLITS:
        (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    link_count = 0; copy_count = 0; label_missing = 0
    manifest_rows = []
    for rec in final_records:
        pool, split, fname, _ = rec
        if pool == "orig":
            src_root = POOL_A_ROOT
            new_fname = f"orig__{fname}"
        else:
            src_root = POOL_B_ROOT
            new_fname = fname  # already prefixed (det_fly__/tib_net__/halmstad_v__)
        src_img = src_root / split / "images" / fname
        src_lbl = src_root / split / "labels" / (Path(fname).stem + ".txt")
        dst_img = OUT_ROOT / split / "images" / new_fname
        dst_lbl = OUT_ROOT / split / "labels" / (Path(new_fname).stem + ".txt")
        r = link_or_copy(src_img, dst_img)
        if r == "link":
            link_count += 1
        elif r == "copy":
            copy_count += 1
        if src_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
        else:
            label_missing += 1
        manifest_rows.append({
            "split": split,
            "filename": new_fname,
            "source_pool": pool,
            "original_filename": fname,
        })
    print(f"  image transfer: link={link_count} copy={copy_count}  label-missing={label_missing}", flush=True)

    # manifest
    MANIFEST = OUT_ROOT / "_source_manifest.csv"
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["split","filename","source_pool","original_filename"])
        wr.writeheader()
        wr.writerows(manifest_rows)
    print(f"  manifest: {MANIFEST}  ({len(manifest_rows)} rows)", flush=True)

    # data.yaml
    yml = f"""# Combined pool: S9-orig-deduped + S11-merged_rgb
# Leak-guarded: cross-pool drops {len(merged_to_drop)}; DUT drops {len(train_to_drop)}
path: {str(OUT_ROOT).replace(chr(92), '/')}
train: train/images
val: val/images
test: test/images
nc: 1
names:
  - drone
"""
    (OUT_ROOT / "data.yaml").write_text(yml, encoding="utf-8")
    print(f"  data.yaml: {OUT_ROOT / 'data.yaml'}", flush=True)

    # ----- 8. Final summary -----
    split_totals = Counter(r[1] for r in final_records)
    pool_split_totals = Counter((r[0], r[1]) for r in final_records)
    print(f"\n{'='*70}", flush=True)
    print(f"FINAL", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  {'pool':<10s} {'train':>6s} {'val':>5s} {'test':>5s} {'total':>6s}", flush=True)
    for pool in ("orig", "merged"):
        tr = pool_split_totals.get((pool, "train"), 0)
        va = pool_split_totals.get((pool, "val"), 0)
        te = pool_split_totals.get((pool, "test"), 0)
        print(f"  {pool:<10s} {tr:>6d} {va:>5d} {te:>5d} {tr+va+te:>6d}", flush=True)
    print(f"  {'TOTAL':<10s} {split_totals['train']:>6d} {split_totals['val']:>5d} {split_totals['test']:>5d} {sum(split_totals.values()):>6d}", flush=True)

    print(f"\n  Cross-pool drops (Pool B side):     {len(merged_to_drop)}", flush=True)
    print(f"  DUT drops (any split contact):      {len(train_to_drop)}", flush=True)
    print(f"    DUT-train hits:                   {dut_split_hit_count.get('train', 0)}", flush=True)
    print(f"    DUT-val hits:                     {dut_split_hit_count.get('val', 0)}", flush=True)
    print(f"    DUT-test hits (CRITICAL):         {dut_split_hit_count.get('test', 0)}", flush=True)
    print(f"  Output: {OUT_ROOT}", flush=True)

    # ----- 9. Markdown summary -----
    md = []
    md.append(f"# Combined pool — build summary\n\n")
    md.append(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    md.append(f"**Pool A (S9-orig-deduped):** {len(A)} images\n")
    md.append(f"**Pool B (S11-merged_rgb):** {len(B)} images\n\n")
    md.append(f"## Step 1a — cross-pool guard (drop Pool B side)\n\n")
    md.append(f"- pairs flagged at hamming<=5: **{len(ab_hits)}**\n")
    md.append(f"- unique merged files dropped: **{len(merged_to_drop)}**\n\n")
    md.append(f"## Step 1b — combined vs DUT\n\n")
    md.append(f"- total combined×DUT pair hits: **{len(dut_hits)}**\n")
    md.append(f"- by DUT split: train={dut_split_hit_count.get('train',0)}, val={dut_split_hit_count.get('val',0)}, **test={dut_split_hit_count.get('test',0)}**\n")
    md.append(f"- unique training images dropped: **{len(train_to_drop)}**\n\n")
    md.append(f"## Final counts (per source × split)\n\n")
    md.append("| pool | train | val | test | total |\n|---|---:|---:|---:|---:|\n")
    for pool in ("orig", "merged"):
        tr = pool_split_totals.get((pool, "train"), 0)
        va = pool_split_totals.get((pool, "val"), 0)
        te = pool_split_totals.get((pool, "test"), 0)
        md.append(f"| {pool} | {tr} | {va} | {te} | {tr+va+te} |\n")
    md.append(f"| **TOTAL** | **{split_totals['train']}** | **{split_totals['val']}** | **{split_totals['test']}** | **{sum(split_totals.values())}** |\n")
    md.append(f"\n## Files written\n\n")
    md.append(f"- `{OUT_ROOT.relative_to(PROJECT_ROOT)}/`\n")
    md.append(f"- `{LEAK_CSV.relative_to(PROJECT_ROOT)}` ({len(ab_hits)+len(dut_hits)} rows)\n")
    md.append(f"- `{MANIFEST.relative_to(PROJECT_ROOT)}` ({len(manifest_rows)} rows)\n")
    SUMMARY_MD.write_text("".join(md), encoding="utf-8")
    print(f"\n  summary md: {SUMMARY_MD}", flush=True)


if __name__ == "__main__":
    main()
