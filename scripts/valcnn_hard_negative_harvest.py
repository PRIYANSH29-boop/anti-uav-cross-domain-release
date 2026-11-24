"""
ValCNN hard-negative harvester.

Run the best drone detector (single-class) on the archive's 727 bird-only
frames. Every detection is a confirmed false positive (frame contains zero
drones by construction). Crop each FP, record confidence, cross-reference
SOURCES.txt sub-source, then pHash-cluster the crops to measure diversity.

Outputs:
  datasets/valcnn/hard_negatives_raw/<orig_stem>__fp<N>.jpg
  datasets/valcnn/_harvest_report.csv
"""
import csv
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import imagehash
from ultralytics import YOLO

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
ARCHIVE = ROOT / "_archive_pre_session10" / "datasets" / "final_merged_4111"
WEIGHTS = ROOT / "models" / "yolo11s_combined_960_seed42_best.pt"
OUT_DIR = ROOT / "datasets" / "valcnn"
CROPS_DIR = OUT_DIR / "hard_negatives_raw"
REPORT_CSV = OUT_DIR / "_harvest_report.csv"

CONF = 0.25
IMGSZ = 960
PHASH_HAMMING_THRESHOLD = 5


def load_sources_manifest(sources_path: Path):
    """split+filename -> (source, original_path)."""
    mapping = {}
    with open(sources_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mapping[(row["split"], row["filename"])] = (
                row["source"],
                row["original_path"],
            )
    return mapping


def classify_sub_source(original_path: str) -> str:
    """Bucket bird frames by basename token (matches the audit taxonomy)."""
    bn = os.path.basename(original_path or "").lower()
    if "unsplash" in bn:
        return "unsplash"
    if "youtube" in bn:
        return "youtube"
    if "bird" in bn or "bbb-" in bn:
        return "bird-named"
    return "other"


def collect_bird_only_frames():
    """Return list of (split, image_path, label_path, image_filename)."""
    frames = []
    for split in ("train", "val", "test"):
        lab_dir = ARCHIVE / "labels" / split
        img_dir = ARCHIVE / "images" / split
        for lp in sorted(lab_dir.glob("*.txt")):
            classes = set()
            with open(lp, "r") as fp:
                for line in fp:
                    line = line.strip()
                    if line:
                        classes.add(int(line.split()[0]))
            # 0 = drone, 1 = bird — bird-only means {1}
            if classes == {1}:
                img_fn = lp.stem + ".jpg"
                ip = img_dir / img_fn
                if ip.exists():
                    frames.append((split, ip, lp, img_fn))
    return frames


def union_find_cluster(hashes, threshold=PHASH_HAMMING_THRESHOLD):
    """Cluster indices by hamming distance <= threshold (O(n^2))."""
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

    # canonical cluster id per index
    canonical = {}
    cluster_ids = []
    for i in range(n):
        r = find(i)
        if r not in canonical:
            canonical[r] = len(canonical)
        cluster_ids.append(canonical[r])
    return cluster_ids, len(canonical)


def main():
    print(f"[init] weights:  {WEIGHTS}")
    print(f"[init] archive:  {ARCHIVE}")
    print(f"[init] out_dir:  {OUT_DIR}")
    print(f"[init] conf={CONF}  imgsz={IMGSZ}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: enumerate bird-only frames
    sources = load_sources_manifest(ARCHIVE / "SOURCES.txt")
    frames = collect_bird_only_frames()
    print(f"[enum] bird-only frames: {len(frames)}")

    # Step 2: detector inference + crop
    model = YOLO(str(WEIGHTS))
    print(f"[model] names: {model.names}")

    fp_records = []  # list of dicts: crop_file, source_frame, split, sub_source, confidence
    frames_with_fp = 0
    per_subsource_frames = Counter()
    per_subsource_fp_frames = Counter()
    per_subsource_fp_crops = Counter()

    t0 = time.time()
    for idx, (split, img_path, lab_path, img_fn) in enumerate(frames, 1):
        src, orig = sources.get((split, img_fn), ("UNKNOWN", ""))
        sub = classify_sub_source(orig)
        per_subsource_frames[sub] += 1

        res = model.predict(
            source=str(img_path),
            imgsz=IMGSZ,
            conf=CONF,
            verbose=False,
            save=False,
        )[0]

        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            if idx % 50 == 0 or idx == len(frames):
                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed else 0
                eta = (len(frames) - idx) / rate if rate else 0
                print(
                    f"[infer] {idx}/{len(frames)}  fp_frames={frames_with_fp}  "
                    f"fp_crops={len(fp_records)}  rate={rate:.2f}f/s  eta={eta:.0f}s"
                )
            continue

        # frame contains FPs
        frames_with_fp += 1
        per_subsource_fp_frames[sub] += 1

        # crop each box from original image
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[warn] cannot open {img_path}: {e}")
            continue

        W, H = img.size
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        stem = img_path.stem
        for i, (xy, c) in enumerate(zip(xyxy, confs)):
            x1, y1, x2, y2 = xy
            x1 = max(0, int(round(x1)))
            y1 = max(0, int(round(y1)))
            x2 = min(W, int(round(x2)))
            y2 = min(H, int(round(y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img.crop((x1, y1, x2, y2))
            # archive reuses filenames across splits (e.g. dvb_avionicsdata_000000.jpg
            # exists separately in train/val/test as different images) — prefix split
            # to keep crop filenames unique
            crop_fn = f"{split}_{stem}__fp{i}.jpg"
            crop_path = CROPS_DIR / crop_fn
            crop.save(crop_path, "JPEG", quality=92)
            fp_records.append(
                {
                    "crop_file": crop_fn,
                    "source_frame": img_fn,
                    "split": split,
                    "sub_source": sub,
                    "confidence": float(c),
                }
            )
            per_subsource_fp_crops[sub] += 1

        if idx % 50 == 0 or idx == len(frames):
            elapsed = time.time() - t0
            rate = idx / elapsed if elapsed else 0
            eta = (len(frames) - idx) / rate if rate else 0
            print(
                f"[infer] {idx}/{len(frames)}  fp_frames={frames_with_fp}  "
                f"fp_crops={len(fp_records)}  rate={rate:.2f}f/s  eta={eta:.0f}s"
            )

    elapsed = time.time() - t0
    print(f"[infer] DONE in {elapsed:.0f}s")
    print(f"[harvest] frames with >=1 FP: {frames_with_fp}/{len(frames)}")
    print(f"[harvest] total FP crops:     {len(fp_records)}")

    # Step 3: pHash cluster the crops
    print("[phash] hashing crops...")
    hashes = []
    valid_records = []
    for r in fp_records:
        try:
            h = imagehash.phash(Image.open(CROPS_DIR / r["crop_file"]).convert("RGB"))
            hashes.append(h)
            valid_records.append(r)
        except Exception as e:
            print(f"[warn] phash failed for {r['crop_file']}: {e}")

    print(f"[phash] union-find clustering (hamming<={PHASH_HAMMING_THRESHOLD}) over {len(hashes)} crops...")
    cluster_ids, n_clusters = union_find_cluster(hashes, PHASH_HAMMING_THRESHOLD)

    for r, cid in zip(valid_records, cluster_ids):
        r["phash_cluster_id"] = cid

    print(f"[phash] unique clusters: {n_clusters}  /  crops: {len(valid_records)}")

    # Write CSV report
    print(f"[csv] writing {REPORT_CSV}")
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "crop_file",
                "source_frame",
                "split",
                "sub_source",
                "confidence",
                "phash_cluster_id",
            ],
        )
        w.writeheader()
        for r in valid_records:
            w.writerow(r)

    # Summary stats
    print("\n========== HARVEST SUMMARY ==========")
    print(f"bird-only frames scanned:        {len(frames)}")
    print(f"frames with >=1 false positive:  {frames_with_fp}  "
          f"({100*frames_with_fp/len(frames):.1f}%)")
    print(f"total FP crops harvested:        {len(valid_records)}")

    if valid_records:
        confs = sorted(r["confidence"] for r in valid_records)
        n = len(confs)
        median = confs[n // 2] if n % 2 == 1 else 0.5 * (confs[n // 2 - 1] + confs[n // 2])
        hi = sum(1 for c in confs if c >= 0.5)
        bd = sum(1 for c in confs if c < 0.5)
        print(f"\nconfidence distribution:")
        print(f"  min:    {confs[0]:.3f}")
        print(f"  median: {median:.3f}")
        print(f"  max:    {confs[-1]:.3f}")
        print(f"  high-conf  (>=0.50): {hi}  ({100*hi/n:.1f}%)")
        print(f"  borderline (0.25-0.5): {bd}  ({100*bd/n:.1f}%)")

    print(f"\nsub-source bird-confusion (frames-with-FP / total bird frames in sub-source):")
    for sub in sorted(per_subsource_frames, key=lambda s: -per_subsource_frames[s]):
        nf = per_subsource_frames[sub]
        ff = per_subsource_fp_frames[sub]
        cc = per_subsource_fp_crops[sub]
        rate = 100 * ff / nf if nf else 0
        print(f"  {sub:12s} frames={nf:4d}  fp_frames={ff:4d} ({rate:5.1f}%)  fp_crops={cc:4d}")

    print(f"\npHash diversity (hamming<={PHASH_HAMMING_THRESHOLD}):")
    print(f"  unique scene-clusters: {n_clusters}")
    print(f"  total crops:           {len(valid_records)}")
    if valid_records:
        print(f"  redundancy ratio:      {len(valid_records)/n_clusters:.2f}x")

    print(f"\nartifacts:")
    print(f"  crops:  {CROPS_DIR}")
    print(f"  report: {REPORT_CSV}")
    print("========== END ==========")


if __name__ == "__main__":
    main()
