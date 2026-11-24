"""
Read-only audit of the EfficientNetB0 type-classifier dataset.

Target: _archive_pre_session10/datasets/drone_type_crops/
Same recon style as the ValCNN bird-data audit.

Sections:
  1. STRUCTURE  — splits, classes, file counts
  2. CLASS BALANCE — FW vs RW per split, skew analysis
  3. PROVENANCE — source-prefix breakdown per class/split
  4. LEAKAGE CHECK — pHash union-find, residual cross-split near-dups
  5. SAMPLES — 3 sample filenames per class + crop dimension stats

Output: outputs/efficientnet_dataset_audit.json + console report
NO changes to anything on disk.
"""
import os
import csv
import io
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import imagehash

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
DS = ROOT / "_archive_pre_session10" / "datasets" / "drone_type_crops"
QUAR_DIR = DS / "_quarantine_cross_split_dupes"
OUT_JSON = ROOT / "outputs" / "efficientnet_dataset_audit.json"

PHASH_HAMMING_THRESHOLD = 5
SAMPLES_PER_CLASS = 3


def detect_source(filename: str) -> str:
    """Bucket a filename to a Roboflow source class."""
    stem = filename
    # Named prefixes used by the Roboflow drone-detect-suvzw 10-class set
    named = ("Quadcopter", "Mavic", "Cinewoop", "Phantom", "DJI_FPV",
             "Pluto", "VTOL", "fixedwing", "helicopter")
    for n in named:
        if stem.startswith(n + "__"):
            return n
    # Octocopter / hexacopter prefixes (no double-underscore separator)
    if stem.startswith("octocopter"):
        return "octocopter"
    if stem.startswith("hexacopter"):
        return "hexacopter"
    if stem.startswith("helicopter"):
        return "helicopter"
    # Pure numeric stems
    if re.match(r"^\d+_(jpg|png)\.rf\.", stem):
        return "bare-numeric"
    return "unknown"


def hash_dir(dirpath: Path):
    files = []
    hashes = []
    bad = 0
    for p in sorted(dirpath.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            h = imagehash.phash(Image.open(p).convert("RGB"))
        except Exception as e:
            bad += 1
            continue
        files.append(p)
        hashes.append(h)
    return files, hashes, bad


def phash_uint64(h):
    bits = h.hash.flatten().astype(np.uint8)
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | np.uint64(int(b))
    return v


def hamming_matrix(uints_a, uints_b):
    """Return min hamming for each a vs all b. uints_b small enough to fit."""
    out_min = np.zeros(len(uints_a), dtype=np.int32)
    out_argmin = np.zeros(len(uints_a), dtype=np.int32)
    for i, v in enumerate(uints_a):
        xor = np.bitwise_xor(uints_b, v)
        bytes_view = xor.view(np.uint8).reshape(-1, 8)
        pc = np.unpackbits(bytes_view, axis=1).sum(axis=1)
        out_min[i] = int(pc.min())
        out_argmin[i] = int(pc.argmin())
    return out_min, out_argmin


def main():
    t0 = time.time()
    print(f"[init] audit target: {DS}")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # ---------- 1. STRUCTURE ----------
    splits = ("train", "val", "test")
    classes = ("fixed_wing", "rotary_wing", "unknown")  # check all three; unknown may not exist
    structure = {}
    file_index = {}  # (split, cls) -> list of Path
    for s in splits:
        structure[s] = {}
        for c in classes:
            d = DS / s / c
            if d.exists() and d.is_dir():
                files = sorted(
                    p for p in d.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                )
                structure[s][c] = {"path": str(d), "n": len(files)}
                file_index[(s, c)] = files
            else:
                structure[s][c] = {"path": str(d), "n": None}  # missing folder

    quar_log = QUAR_DIR / "quarantine_log.csv"
    quar_count = 0
    if QUAR_DIR.exists():
        quar_count = sum(1 for p in QUAR_DIR.iterdir() if p.suffix.lower() == ".jpg")
    quar_rows = []
    if quar_log.exists():
        with open(quar_log, "r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            for row in r:
                quar_rows.append(row)

    print("\n========== 1. STRUCTURE ==========")
    print(f"dataset root: {DS}")
    print(f"{'split':<6} {'fixed_wing':>12} {'rotary_wing':>12} {'unknown':>10} {'TOTAL':>8}")
    for s in splits:
        fw = structure[s]["fixed_wing"]["n"]
        rw = structure[s]["rotary_wing"]["n"]
        un = structure[s]["unknown"]["n"]
        un_str = "MISSING" if un is None else str(un)
        total = (fw or 0) + (rw or 0)
        print(f"{s:<6} {fw if fw is not None else 'MISSING':>12} "
              f"{rw if rw is not None else 'MISSING':>12} {un_str:>10} {total:>8}")
    grand_total = sum(
        (structure[s][c]["n"] or 0)
        for s in splits for c in classes
    )
    print(f"GRAND TOTAL: {grand_total}")
    print(f"quarantine folder: {QUAR_DIR} (jpg count={quar_count}, log rows={len(quar_rows)})")
    print(f"dissertation claim: 5,997 total (train 4,208 / val 1,197 / test 592)")
    print(f"unknown class: {'PRESENT' if any(structure[s]['unknown']['n'] for s in splits) else 'ABSENT — matches dissertation claim'}")

    # ---------- 2. CLASS BALANCE ----------
    print("\n========== 2. CLASS BALANCE ==========")
    balance = {}
    for s in splits:
        fw = structure[s]["fixed_wing"]["n"] or 0
        rw = structure[s]["rotary_wing"]["n"] or 0
        total = fw + rw
        if total == 0:
            continue
        fw_frac = fw / total
        rw_frac = rw / total
        skew = rw / max(fw, 1)
        balance[s] = {
            "fw": fw, "rw": rw,
            "fw_frac": fw_frac, "rw_frac": rw_frac,
            "rw_over_fw_ratio": skew,
        }
        majority_baseline = max(fw_frac, rw_frac)
        print(f"{s:<6}  FW={fw:>4} ({fw_frac*100:5.1f}%)   "
              f"RW={rw:>4} ({rw_frac*100:5.1f}%)   "
              f"RW:FW={skew:.2f}x   majority-class baseline={majority_baseline*100:.2f}%")
    print("\nNote: a flat 'predict-RW-always' classifier on the test split would already "
          "score the rotary-wing fraction. The headline 99.50% accuracy must be read "
          "against that majority baseline; balanced accuracy is the fairer metric.")

    # ---------- 3. PROVENANCE / SOURCE ----------
    print("\n========== 3. PROVENANCE / SOURCE ==========")
    print("Each crop is named <source-prefix>__<file>_<jpg|png>.rf.<HASH>_<idx>.<ext>.")
    print("This audit buckets by the leading source prefix.\n")
    prov = {}
    for s in splits:
        prov[s] = {}
        for c in ("fixed_wing", "rotary_wing"):
            files = file_index.get((s, c), [])
            ctr = Counter(detect_source(p.name) for p in files)
            prov[s][c] = dict(ctr)
            print(f"--- {s} / {c} (n={len(files)}) ---")
            for src, n in ctr.most_common():
                print(f"   {src:<14} {n:>5}")

    # Aggregate distinct source kinds per class (train+val+test)
    fw_sources = Counter()
    rw_sources = Counter()
    for s in splits:
        for src, n in prov[s].get("fixed_wing", {}).items():
            fw_sources[src] += n
        for src, n in prov[s].get("rotary_wing", {}).items():
            rw_sources[src] += n
    print(f"\nDistinct source kinds  FW: {len(fw_sources)} ({sorted(fw_sources.keys())})")
    print(f"Distinct source kinds  RW: {len(rw_sources)} ({sorted(rw_sources.keys())})")
    print("\nInterpretation: low source-kind count + heavy single-source concentration "
          "implies the same domain risk that hit ValCNN bird-suppression. Check the "
          "per-class table above for whether any single source dominates a class.")

    # ---------- 4. LEAKAGE CHECK ----------
    print("\n========== 4. LEAKAGE CHECK (pHash hamming <= 5 cross-split) ==========")
    # Hash everything, organised by split
    hashes_by_split = {}
    files_by_split = {}
    bad_by_split = {}
    for s in splits:
        files_all = []
        hashes_all = []
        bad_total = 0
        for c in ("fixed_wing", "rotary_wing"):
            d = DS / s / c
            if not d.exists():
                continue
            fs, hs, bad = hash_dir(d)
            for fp, h in zip(fs, hs):
                files_all.append((c, fp))
                hashes_all.append(h)
            bad_total += bad
        files_by_split[s] = files_all
        hashes_by_split[s] = hashes_all
        bad_by_split[s] = bad_total
        print(f"  hashed {s}: n={len(files_all)} (failed={bad_total})")

    # Convert to uint64 arrays
    uints_by_split = {
        s: np.array([phash_uint64(h) for h in hashes_by_split[s]], dtype=np.uint64)
        for s in splits
    }
    # Within-split unique cluster count via union-find with hamming <= 5
    def union_find_cluster(uints, threshold=PHASH_HAMMING_THRESHOLD):
        n = len(uints)
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        # Pairwise (n is small enough — 4208, 1197, 592)
        bytes_per = uints.view(np.uint8).reshape(-1, 8)
        for i in range(n):
            xor = np.bitwise_xor(uints[i+1:], uints[i])
            if len(xor) == 0:
                continue
            bv = xor.view(np.uint8).reshape(-1, 8)
            pc = np.unpackbits(bv, axis=1).sum(axis=1)
            for j_off, d in enumerate(pc):
                if d <= threshold:
                    union(i, i + 1 + j_off)
        canonical = {}
        for i in range(n):
            r = find(i)
            if r not in canonical:
                canonical[r] = len(canonical)
        return len(canonical)

    print("\nWithin-split unique-cluster counts (effective diversity, hamming<=5):")
    diversity = {}
    for s in splits:
        if len(uints_by_split[s]) == 0:
            continue
        # Skip on very large splits if time would be quadratic-prohibitive — 4208^2/2 ≈ 8.8M pairs, fine
        n_clust = union_find_cluster(uints_by_split[s])
        diversity[s] = {
            "total": int(len(uints_by_split[s])),
            "unique_clusters": int(n_clust),
            "redundancy": float(len(uints_by_split[s]) / max(n_clust, 1)),
        }
        print(f"  {s:<6} total={diversity[s]['total']:>4}  unique={n_clust:>4}  "
              f"redundancy={diversity[s]['redundancy']:.2f}x")

    # Cross-split residual leakage
    print("\nCross-split residual near-duplicates (hamming <= 5):")
    cross = {}
    cross_examples = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ua = uints_by_split[a]
        ub = uints_by_split[b]
        if len(ua) == 0 or len(ub) == 0:
            continue
        mins_a, argmin_a = hamming_matrix(ua, ub)
        leak_idx = np.where(mins_a <= PHASH_HAMMING_THRESHOLD)[0]
        leak_count = int(len(leak_idx))
        # Also class-mismatch among leaks
        class_mismatch = 0
        for k in leak_idx:
            cls_a = files_by_split[a][int(k)][0]
            cls_b = files_by_split[b][int(argmin_a[int(k)])][0]
            if cls_a != cls_b:
                class_mismatch += 1
            if len(cross_examples) < 12:
                cross_examples.append({
                    "split_a": a, "class_a": cls_a, "file_a": files_by_split[a][int(k)][1].name,
                    "split_b": b, "class_b": cls_b, "file_b": files_by_split[b][int(argmin_a[int(k)])][1].name,
                    "hamming": int(mins_a[int(k)]),
                })
        cross[f"{a}_vs_{b}"] = {
            "leaks": leak_count,
            "class_mismatch_within_leaks": class_mismatch,
        }
        print(f"  {a:<5} vs {b:<5}  leaks={leak_count:>3}  "
              f"(class-mismatch within leaks={class_mismatch})")

    if cross_examples:
        print("\nExamples of residual cross-split near-duplicates:")
        for ex in cross_examples[:8]:
            print(f"  [h={ex['hamming']}] {ex['split_a']}/{ex['class_a']}/{ex['file_a']}")
            print(f"        <-> {ex['split_b']}/{ex['class_b']}/{ex['file_b']}")

    print(f"\nQuarantine log says {len(quar_rows)} rows logged "
          f"({quar_count} jpg files in _quarantine_cross_split_dupes/). "
          f"Session 5 quarantined 16 cross-split dupes — residual cross-split "
          f"leak count above is what survived that pass.")

    # ---------- 5. SAMPLES ----------
    print("\n========== 5. SAMPLES ==========")
    samples = {}
    for s in splits:
        for c in ("fixed_wing", "rotary_wing"):
            files = file_index.get((s, c), [])[:SAMPLES_PER_CLASS]
            entries = []
            for fp in files:
                try:
                    im = Image.open(fp)
                    w, h = im.size
                    mode = im.mode
                    fsize = fp.stat().st_size
                except Exception as e:
                    w = h = -1; mode = "ERR"; fsize = -1
                entries.append({
                    "name": fp.name, "w": w, "h": h, "mode": mode, "bytes": fsize,
                })
            samples[f"{s}/{c}"] = entries
            print(f"--- {s} / {c} ---")
            for e in entries:
                print(f"   {e['name']}  ({e['w']}x{e['h']}, {e['mode']}, {e['bytes']} bytes)")

    # Quick crop-size distribution per class (train only, faster signal)
    print("\nCrop-size distribution (train set only):")
    for c in ("fixed_wing", "rotary_wing"):
        files = file_index.get(("train", c), [])
        sizes = []
        for fp in files[:600]:  # sample up to 600 for speed
            try:
                w, h = Image.open(fp).size
                sizes.append(min(w, h))
            except Exception:
                continue
        if not sizes:
            continue
        arr = np.array(sizes)
        print(f"  {c}  n_sampled={len(arr)}  "
              f"min={arr.min()}  p25={int(np.percentile(arr,25))}  "
              f"median={int(np.median(arr))}  p75={int(np.percentile(arr,75))}  "
              f"max={arr.max()}  pct<100px={(arr<100).mean()*100:.1f}%")

    # ---------- Save JSON summary ----------
    summary = {
        "dataset_root": str(DS),
        "phash_hamming_threshold": PHASH_HAMMING_THRESHOLD,
        "structure": structure,
        "grand_total": grand_total,
        "quarantine": {
            "dir": str(QUAR_DIR),
            "jpg_count": quar_count,
            "log_rows_incl_header": len(quar_rows),
        },
        "class_balance": balance,
        "provenance_per_split_class": prov,
        "distinct_source_kinds": {
            "fixed_wing": dict(fw_sources),
            "rotary_wing": dict(rw_sources),
        },
        "within_split_diversity": diversity,
        "cross_split_leakage": cross,
        "cross_split_examples": cross_examples,
        "samples_per_class_split": samples,
        "wall_seconds": time.time() - t0,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n[save] {OUT_JSON}")
    print(f"[done] wall time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
