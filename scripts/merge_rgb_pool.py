"""
Merge three RGB-source deduped YOLO datasets into one training pool:

  det_fly_yolo_dedup        (RGB chase-drone capture, 4K)
  tib_net_yolo_dedup        (RGB curated stills, 1080p / 540p)
  halmstad_v_yolo_dedup     (RGB low-res visible, 640x512)

Existing cluster-based train/val/test splits are PRESERVED — this script just
concatenates the splits, prefixes filenames by source for collision-safety and
human-readability, and writes a sidecar manifest so per-dataset metrics can be
computed at eval time without re-splitting.

Halmstad IR is NOT merged — it remains a separate held-out thermal probe set.

Output:
  datasets/merged_rgb_yolo/
    train/images/   train/labels/
    val/images/     val/labels/
    test/images/    test/labels/
    data.yaml
    _source_manifest.csv    (split, filename, source_dataset, original_filename)

Verification:
  - Re-hash the merged pool images (multiprocessing).
  - Confirm cross-split hamming<=5 hits == 0 across all source pairs.

Halt before any training/augmentation work.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

OUT_ROOT = PROJECT_ROOT / "datasets" / "merged_rgb_yolo"
MANIFEST_PATH = OUT_ROOT / "_source_manifest.csv"
SUMMARY_MD = AUDIT_DIR / "_merged_rgb_pool_summary.md"
HELDOUT_IR_ROOT = PROJECT_ROOT / "datasets" / "halmstad_ir_yolo_dedup"

HAM_THRESHOLD = 5
SPLITS = ("train", "val", "test")
SOURCES = {
    "det_fly":     PROJECT_ROOT / "datasets" / "det_fly_yolo_dedup",
    "tib_net":     PROJECT_ROOT / "datasets" / "tib_net_yolo_dedup",
    "halmstad_v":  PROJECT_ROOT / "datasets" / "halmstad_v_yolo_dedup",
}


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


def hash_one(args):
    new_filename, abspath_str = args
    p = Path(abspath_str)
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im)
        return (new_filename, int(str(h), 16), None)
    except Exception as e:
        return (new_filename, None, str(e))


def popcount_u64(x_arr):
    x = x_arr - ((x_arr >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)


def count_cross_split_hits(hashes_by_split):
    """Count cross-split pairs with hamming <= HAM_THRESHOLD."""
    has_bc = hasattr(np, "bitwise_count")
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    totals = {}
    for a, b in pairs:
        ha, hb = hashes_by_split[a], hashes_by_split[b]
        if len(ha) == 0 or len(hb) == 0:
            totals[(a, b)] = 0
            continue
        arr_a = np.array(ha, dtype=np.uint64)
        arr_b = np.array(hb, dtype=np.uint64)
        count = 0
        for i in range(len(arr_a)):
            x = np.bitwise_xor(arr_a[i], arr_b)
            ham = np.bitwise_count(x).astype(np.int32) if has_bc else popcount_u64(x)
            count += int((ham <= HAM_THRESHOLD).sum())
        totals[(a, b)] = count
    return totals


def main():
    print("=" * 70, flush=True)
    print("MERGE RGB POOL  (det_fly + tib_net + halmstad_v)", flush=True)
    print("=" * 70, flush=True)

    # ---- destination ----
    if OUT_ROOT.exists():
        print(f"\n  removing existing {OUT_ROOT}", flush=True)
        shutil.rmtree(OUT_ROOT)
    for split in SPLITS:
        (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    # ---- merge ----
    manifest_rows = []
    per_source_counts = defaultdict(lambda: defaultdict(int))
    link_count = 0
    copy_count = 0
    label_missing = 0

    print("\n[merge] hardlinking images + copying labels...", flush=True)
    for source, root in SOURCES.items():
        if not root.exists():
            print(f"  ERROR: source missing: {root}", flush=True)
            sys.exit(1)
        for split in SPLITS:
            src_img_dir = root / split / "images"
            src_lbl_dir = root / split / "labels"
            if not src_img_dir.exists():
                print(f"  WARN: {src_img_dir} missing", flush=True)
                continue
            for src_img in sorted(src_img_dir.iterdir()):
                if src_img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                original = src_img.name
                new_name = f"{source}__{original}"
                dst_img = OUT_ROOT / split / "images" / new_name
                r = link_or_copy(src_img, dst_img)
                if r == "link":
                    link_count += 1
                elif r == "copy":
                    copy_count += 1
                # label
                src_lbl = src_lbl_dir / (src_img.stem + ".txt")
                if src_lbl.exists():
                    dst_lbl = OUT_ROOT / split / "labels" / (Path(new_name).stem + ".txt")
                    shutil.copy2(src_lbl, dst_lbl)
                else:
                    label_missing += 1
                manifest_rows.append({
                    "split": split,
                    "filename": new_name,
                    "source_dataset": source,
                    "original_filename": original,
                })
                per_source_counts[source][split] += 1

    print(f"  image transfer: link={link_count} copy={copy_count}  label-missing={label_missing}", flush=True)

    # ---- manifest ----
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "filename", "source_dataset", "original_filename"])
        wr.writeheader()
        wr.writerows(manifest_rows)
    print(f"  manifest: {MANIFEST_PATH}  ({len(manifest_rows)} rows)", flush=True)

    # ---- data.yaml ----
    yml = f"""# Merged RGB drone-detection pool
# Sources: det_fly + tib_net + halmstad_v (deduped + cluster-split)
# Halmstad IR is held out separately at datasets/halmstad_ir_yolo_dedup/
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

    # ---- per-source / per-split summary ----
    split_totals = {s: 0 for s in SPLITS}
    for source in SOURCES:
        for split in SPLITS:
            split_totals[split] += per_source_counts[source][split]

    print(f"\n  per-source breakdown:", flush=True)
    print(f"    {'source':<13s} {'train':>6s} {'val':>5s} {'test':>5s} {'total':>6s}", flush=True)
    for source in SOURCES:
        sc = per_source_counts[source]
        total = sc["train"] + sc["val"] + sc["test"]
        print(f"    {source:<13s} {sc['train']:>6d} {sc['val']:>5d} {sc['test']:>5d} {total:>6d}", flush=True)
    print(f"    {'TOTAL':<13s} {split_totals['train']:>6d} {split_totals['val']:>5d} {split_totals['test']:>5d} {sum(split_totals.values()):>6d}", flush=True)

    # ---- verify cross-split residual via re-hash ----
    print(f"\n[verify] re-hashing merged pool to confirm cross-split residual = 0...", flush=True)
    jobs = []
    for split in SPLITS:
        for p in sorted((OUT_ROOT / split / "images").iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                jobs.append((p.name, str(p)))
    print(f"  hashing {len(jobs)} images...", flush=True)
    workers = max(1, mp.cpu_count() // 2)
    t0 = time.time()
    results = {}
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(hash_one, jobs, chunksize=50), 1):
            name, hv, err = r
            if err is None:
                results[name] = hv
    print(f"  done in {time.time()-t0:.1f}s. {len(results)} hashes.", flush=True)

    # group hashes by split (from manifest)
    hashes_by_split = {s: [] for s in SPLITS}
    for row in manifest_rows:
        h = results.get(row["filename"])
        if h is not None:
            hashes_by_split[row["split"]].append(h)
    print(f"  hashes per split: train={len(hashes_by_split['train'])}  val={len(hashes_by_split['val'])}  test={len(hashes_by_split['test'])}", flush=True)

    hits = count_cross_split_hits(hashes_by_split)
    print(f"  train x val:  {hits[('train','val')]}", flush=True)
    print(f"  train x test: {hits[('train','test')]}", flush=True)
    print(f"  val   x test: {hits[('val','test')]}", flush=True)
    total_resid = sum(hits.values())

    # ---- heldout IR check (must be untouched) ----
    print(f"\n[heldout] halmstad IR untouched check:", flush=True)
    ir_counts = {}
    for split in SPLITS:
        d = HELDOUT_IR_ROOT / split / "images"
        ir_counts[split] = len(list(d.iterdir())) if d.exists() else 0
    ir_total = sum(ir_counts.values())
    print(f"    halmstad_ir_yolo_dedup: train={ir_counts['train']} val={ir_counts['val']} test={ir_counts['test']} (total {ir_total})  -- NOT in merge", flush=True)

    # ---- per-source test/val flag ----
    print(f"\n[honesty check] per-source split sizes:", flush=True)
    SMALL = 100
    flags = []
    for source in SOURCES:
        for split in ("val", "test"):
            n = per_source_counts[source][split]
            mark = " <-- BELOW 100, indicative-only" if n < SMALL else ""
            line = f"    {source} {split:<5s}: {n:>4d}{mark}"
            print(line, flush=True)
            if n < SMALL:
                flags.append((source, split, n))

    # ---- write Markdown summary ----
    md_lines = []
    md_lines.append("# Merged RGB drone-detection pool — summary\n")
    md_lines.append(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    md_lines.append(f"**Pool root:** `{OUT_ROOT}`\n")
    md_lines.append(f"**Manifest:** `{MANIFEST_PATH.relative_to(PROJECT_ROOT)}`\n")
    md_lines.append("\n## Sources\n")
    md_lines.append("| Source | Native res | Provenance |\n|---|---|---|\n")
    md_lines.append("| det_fly | 3840x2160 | Westlake chase-drone, MIT |\n")
    md_lines.append("| tib_net | 1920x1080 + 960x540 | Curated stills, CC-BY 4.0 |\n")
    md_lines.append("| halmstad_v | 640x512 | Airport surveillance RGB, CC0 |\n")
    md_lines.append("\n## Counts (per-source × per-split)\n")
    md_lines.append("| Source | train | val | test | total |\n|---|---:|---:|---:|---:|\n")
    for source in SOURCES:
        sc = per_source_counts[source]
        total = sc["train"] + sc["val"] + sc["test"]
        md_lines.append(f"| {source} | {sc['train']} | {sc['val']} | {sc['test']} | {total} |\n")
    md_lines.append(f"| **TOTAL** | **{split_totals['train']}** | **{split_totals['val']}** | **{split_totals['test']}** | **{sum(split_totals.values())}** |\n")
    md_lines.append(f"\n## Cross-split verification (pHash, hamming ≤ {HAM_THRESHOLD})\n\n")
    md_lines.append(f"- train × val: **{hits[('train','val')]}**\n")
    md_lines.append(f"- train × test: **{hits[('train','test')]}**\n")
    md_lines.append(f"- val × test: **{hits[('val','test')]}**\n")
    md_lines.append(f"\n**Total residual: {total_resid}** (expected: 0)\n")
    md_lines.append(f"\n## Held-out halmstad_ir (NOT in merge)\n\n")
    md_lines.append(f"- train: {ir_counts['train']} val: {ir_counts['val']} test: {ir_counts['test']} (total {ir_total})\n")
    md_lines.append(f"- Location: `datasets/halmstad_ir_yolo_dedup/`\n")
    md_lines.append(f"\n## Honesty flags (per-source splits below n=100)\n\n")
    if flags:
        for source, split, n in flags:
            md_lines.append(f"- **{source}/{split}**: {n} images — treat per-source metrics on this split as indicative-only, not publishable headline numbers.\n")
    else:
        md_lines.append("- (none — all per-source splits ≥100)\n")
    SUMMARY_MD.write_text("".join(md_lines), encoding="utf-8")
    print(f"\n  summary md: {SUMMARY_MD}", flush=True)

    # ---- final ----
    print(f"\n{'='*70}", flush=True)
    print(f"FINAL", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  merged pool total: train={split_totals['train']} val={split_totals['val']} test={split_totals['test']} (total {sum(split_totals.values())})", flush=True)
    print(f"  cross-split residual: {total_resid}", flush=True)
    print(f"  held-out IR (untouched): {ir_total} images at {HELDOUT_IR_ROOT}", flush=True)


if __name__ == "__main__":
    main()
