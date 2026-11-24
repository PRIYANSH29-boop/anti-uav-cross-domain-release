"""
ValCNN positive crop harvester.

Crops every ground-truth class-0 (drone) box from the archive's label files,
with ~10% context padding so ValCNN sees a bit of surround at deployment.
pHash-dedups the pool, then samples to a target effective-unique 2:1 ratio
against the previously harvested hard-negative bird crops.

Outputs:
  datasets/valcnn/positives_raw/{split}_{stem}__drone{N}.jpg
  datasets/valcnn/_positive_harvest_report.csv
"""
import csv
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import imagehash

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
ARCHIVE = ROOT / "_archive_pre_session10" / "datasets" / "final_merged_4111"
OUT_DIR = ROOT / "datasets" / "valcnn"
CROPS_DIR = OUT_DIR / "positives_raw"
REPORT_CSV = OUT_DIR / "_positive_harvest_report.csv"

# Reference negatives — the already harvested bird hard-negatives.
# unique clusters from the FP harvest determines the target positives count.
NEG_UNIQUE_CLUSTERS = 744  # from datasets/valcnn/_harvest_report.csv
TARGET_RATIO = 2  # positives : negatives
TARGET_POS = TARGET_RATIO * NEG_UNIQUE_CLUSTERS  # 1488

PAD_FRAC = 0.10            # 10% of box width/height added on each side
PHASH_HAMMING_THRESHOLD = 5
RANDOM_SEED = 42


def load_sources_manifest(sources_path: Path):
    mapping = {}
    with open(sources_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mapping[(row["split"], row["filename"])] = (
                row["source"],
                row["original_path"],
            )
    return mapping


def union_find_cluster(hashes, threshold=PHASH_HAMMING_THRESHOLD):
    n = len(hashes)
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

    for i in range(n):
        for j in range(i + 1, n):
            if hashes[i] - hashes[j] <= threshold:
                union(i, j)

    canonical = {}
    cluster_ids = []
    for i in range(n):
        r = find(i)
        if r not in canonical:
            canonical[r] = len(canonical)
        cluster_ids.append(canonical[r])
    return cluster_ids, len(canonical)


def main():
    print(f"[init] archive: {ARCHIVE}")
    print(f"[init] out_dir: {OUT_DIR}")
    print(f"[init] pad_frac={PAD_FRAC}  target_pos={TARGET_POS} (2x{NEG_UNIQUE_CLUSTERS})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    sources = load_sources_manifest(ARCHIVE / "SOURCES.txt")

    # STEP 1 — crop all GT class-0 boxes
    records = []  # {crop_file, source_frame, split, sub_source}
    t0 = time.time()
    total_label_files = 0
    total_drone_boxes = 0

    for split in ("train", "val", "test"):
        lab_dir = ARCHIVE / "labels" / split
        img_dir = ARCHIVE / "images" / split
        for lp in sorted(lab_dir.glob("*.txt")):
            total_label_files += 1
            img_fn = lp.stem + ".jpg"
            ip = img_dir / img_fn
            with open(lp, "r") as fp:
                lines = [l.strip() for l in fp if l.strip()]
            drone_lines = [l for l in lines if l.split()[0] == "0"]
            if not drone_lines:
                continue
            if not ip.exists():
                continue
            try:
                img = Image.open(ip).convert("RGB")
            except Exception as e:
                print(f"[warn] cannot open {ip}: {e}")
                continue
            W, H = img.size
            src, _ = sources.get((split, img_fn), ("UNKNOWN", ""))

            for i, line in enumerate(drone_lines):
                _, cx, cy, w, h = line.split()
                cx, cy, w, h = float(cx), float(cy), float(w), float(h)
                # convert YOLO normalised to absolute pixel box
                bw, bh = w * W, h * H
                bx1 = cx * W - bw / 2
                by1 = cy * H - bh / 2
                bx2 = cx * W + bw / 2
                by2 = cy * H + bh / 2
                # add PAD_FRAC * box_dim padding on each side
                pad_x = PAD_FRAC * bw
                pad_y = PAD_FRAC * bh
                x1 = max(0, int(round(bx1 - pad_x)))
                y1 = max(0, int(round(by1 - pad_y)))
                x2 = min(W, int(round(bx2 + pad_x)))
                y2 = min(H, int(round(by2 + pad_y)))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = img.crop((x1, y1, x2, y2))
                crop_fn = f"{split}_{lp.stem}__drone{i}.jpg"
                crop.save(CROPS_DIR / crop_fn, "JPEG", quality=92)
                records.append({
                    "crop_file": crop_fn,
                    "source_frame": img_fn,
                    "split": split,
                    "sub_source": src,
                })
                total_drone_boxes += 1

        print(f"[crop] {split} done. cumulative crops={total_drone_boxes}")

    elapsed = time.time() - t0
    print(f"[crop] DONE in {elapsed:.0f}s")
    print(f"[crop] label files scanned: {total_label_files}")
    print(f"[crop] total drone crops:   {total_drone_boxes}")

    # STEP 2 — pHash + cluster
    print("\n[phash] hashing crops...")
    hashes = []
    valid_records = []
    for r in records:
        try:
            h = imagehash.phash(Image.open(CROPS_DIR / r["crop_file"]).convert("RGB"))
            hashes.append(h)
            valid_records.append(r)
        except Exception as e:
            print(f"[warn] phash failed for {r['crop_file']}: {e}")
    print(f"[phash] union-find (hamming<={PHASH_HAMMING_THRESHOLD}) over {len(hashes)} crops...")
    cluster_ids, n_clusters = union_find_cluster(hashes, PHASH_HAMMING_THRESHOLD)
    for r, cid in zip(valid_records, cluster_ids):
        r["phash_cluster_id"] = cid

    print(f"[phash] unique clusters: {n_clusters}")
    print(f"[phash] total crops:     {len(valid_records)}")
    print(f"[phash] redundancy:      {len(valid_records)/n_clusters:.2f}x")

    # === STEP 2 RESULT ===
    print("\n========== STEP 2: EFFECTIVE POOL SIZE ==========")
    print(f"total GT drone crops:           {len(valid_records)}")
    print(f"unique pHash clusters (h<=5):   {n_clusters}    <-- effective drone pool")
    print(f"redundancy ratio:               {len(valid_records)/n_clusters:.2f}x")
    print("=================================================")

    # STEP 3 — sample to target ratio
    # group records by cluster
    cluster_to_records = defaultdict(list)
    for r in valid_records:
        cluster_to_records[r["phash_cluster_id"]].append(r)

    rng = random.Random(RANDOM_SEED)
    # one representative per cluster (random pick within cluster for variety)
    cluster_reps = []
    for cid, rs in cluster_to_records.items():
        rep = rng.choice(rs)
        cluster_reps.append(rep)

    print(f"\n[sample] cluster reps available: {len(cluster_reps)}")
    print(f"[sample] target positives:       {TARGET_POS}")

    if len(cluster_reps) >= TARGET_POS:
        # Stratified random sample by sub_source, proportional to subsource cluster counts.
        # Group reps by sub_source.
        by_sub = defaultdict(list)
        for r in cluster_reps:
            by_sub[r["sub_source"]].append(r)
        total = len(cluster_reps)
        sample = []
        # exact proportional allocation with largest-remainder rounding
        alloc_float = {s: TARGET_POS * len(rs) / total for s, rs in by_sub.items()}
        alloc_int = {s: int(v) for s, v in alloc_float.items()}
        remainder = TARGET_POS - sum(alloc_int.values())
        # distribute remainder by largest fractional part
        frac_order = sorted(by_sub.keys(), key=lambda s: -(alloc_float[s] - alloc_int[s]))
        for s in frac_order[:remainder]:
            alloc_int[s] += 1
        for s, rs in by_sub.items():
            k = min(alloc_int[s], len(rs))
            sample.extend(rng.sample(rs, k))
        # tighten in case of rounding (rare)
        if len(sample) > TARGET_POS:
            sample = rng.sample(sample, TARGET_POS)
        elif len(sample) < TARGET_POS:
            remaining = [r for r in cluster_reps if r not in sample]
            sample.extend(rng.sample(remaining, TARGET_POS - len(sample)))
        achieved_ratio = TARGET_POS / NEG_UNIQUE_CLUSTERS
        ratio_msg = "TARGET MET"
    else:
        sample = cluster_reps
        achieved_ratio = len(sample) / NEG_UNIQUE_CLUSTERS
        ratio_msg = "TARGET NOT MET — using all unique reps"

    selected_set = {r["crop_file"] for r in sample}
    for r in valid_records:
        r["in_sample"] = "1" if r["crop_file"] in selected_set else "0"

    # === STEP 3 RESULT ===
    print("\n========== STEP 3: SAMPLE TO 2:1 ==========")
    print(f"target positives (2 x {NEG_UNIQUE_CLUSTERS}):  {TARGET_POS}")
    print(f"effective drone pool (unique clusters): {len(cluster_reps)}")
    print(f"sampled positives:                      {len(sample)}    [{ratio_msg}]")
    print(f"achieved positives:negatives (effective-unique): "
          f"{len(sample)}:{NEG_UNIQUE_CLUSTERS}  =  {achieved_ratio:.3f}:1")
    print("===========================================")

    # sub-source distribution of sample
    sample_sub = Counter(r["sub_source"] for r in sample)
    pool_sub = Counter(r["sub_source"] for r in cluster_reps)
    print("\n[sample] sub_source distribution (sampled / pool):")
    for s in sorted(pool_sub, key=lambda x: -pool_sub[x]):
        print(f"  {s:25s}  sample={sample_sub[s]:5d}   pool={pool_sub[s]:5d}")

    # STEP 4 — write CSV
    print(f"\n[csv] writing {REPORT_CSV}")
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "crop_file",
                "source_frame",
                "split",
                "sub_source",
                "phash_cluster_id",
                "in_sample",
            ],
        )
        w.writeheader()
        for r in valid_records:
            w.writerow(r)

    print("\n========== FINAL SUMMARY ==========")
    print(f"GT drone crops total:                  {len(valid_records)}")
    print(f"Unique pHash clusters (effective):     {len(cluster_reps)}")
    print(f"Sampled positives (in_sample=1):       {len(sample)}")
    print(f"Negatives (from prior FP harvest):     {NEG_UNIQUE_CLUSTERS} unique clusters / 775 crops")
    print(f"Effective-unique pos:neg ratio:        {achieved_ratio:.3f} : 1")
    print(f"\nartifacts:")
    print(f"  crops:  {CROPS_DIR}")
    print(f"  report: {REPORT_CSV}")
    print("===================================")


if __name__ == "__main__":
    main()
