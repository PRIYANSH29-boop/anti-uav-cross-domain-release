"""
STEP 2 — Dataset Merger, Converter & Cleaner
Merges all datasets into one clean YOLO dataset.
Usage: python step2_merge.py
Requirements: pip install opencv-python Pillow imagehash tqdm
"""

import os, cv2, json, glob, shutil, hashlib, random
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

try:
    import imagehash
    from PIL import Image
    PHASH_AVAILABLE = True
except ImportError:
    PHASH_AVAILABLE = False
    print("[WARNING] imagehash not installed. pip install imagehash Pillow\n")

# ═══════════════════════════════════════════════════════════════
#  PATHS — exact paths matching your folder structure
# ═══════════════════════════════════════════════════════════════
BASE       = os.path.join(os.path.expanduser("~"), "Desktop", "UAV_PROJECT")
RAW        = os.path.join(BASE, "datasets", "raw")
OUTPUT_DIR = os.path.join(BASE, "datasets", "final_merged")

DATASETS = [
    {
        "name"     : "Mendeley",
        "path"     : os.path.join(RAW, "mendeley", "archive (5)", "BirdVsDrone"),
        "format"   : "folders",   # has Birds/ and Drones/ subfolders
        "class_map": {"drones": 0, "birds": 1}
    },
    {
        "name"     : "DUT_Anti_UAV",
        "path"     : os.path.join(RAW, "dut_anti_uav", "archive (4)", "dataset"),
        "format"   : "folders",   # has bird/ and drone/ subfolders
        "class_map": {"drone": 0, "bird": 1}
    },
    {
        "name"     : "Kaggle_Bird_Drone",
        "path"     : os.path.join(RAW, "kaggle_bird_drone", "Dataset"),
        "format"   : "yolo",      # has train/val/test with images+labels
        "class_map": {0: 0, 1: 1}
    },
    {
        "name"     : "Drone_vs_Bird",
        "path"     : os.path.join(RAW, "drone_vs_bird", "Dataset"),
        "format"   : "yolo",      # has train/val/test with images+labels
        "class_map": {0: 0, 1: 1}
    },
]

# ─── Settings ─────────────────────────────────────────────────
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.20
TEST_RATIO     = 0.10
MIN_BOX_AREA   = 0.0004
MAX_BOX_AREA   = 0.80
BLUR_THRESHOLD = 50.0
PHASH_THRESHOLD= 8
CLASS_NAMES    = ["drone", "bird"]
# ─────────────────────────────────────────────────────────────

def find_images(folder):
    images = []
    for ext in ["jpg","jpeg","png","JPG","JPEG","PNG"]:
        images += glob.glob(os.path.join(folder,"**",f"*.{ext}"), recursive=True)
    return list(set(images))

def yolo_label_path(img_path):
    p = Path(img_path)
    for candidate in [
        p.parent.parent / "labels" / p.parent.name / (p.stem + ".txt"),
        p.parent / (p.stem + ".txt"),
    ]:
        if candidate.exists():
            return str(candidate)
    return None

def read_yolo_labels(label_path):
    if not label_path or not os.path.exists(label_path):
        return []
    labels = []
    with open(label_path, "r", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    labels.append((int(parts[0]), float(parts[1]),
                                   float(parts[2]), float(parts[3]), float(parts[4])))
                except:
                    pass
    return labels

def box_valid(cx, cy, w, h):
    return (MIN_BOX_AREA <= w*h <= MAX_BOX_AREA and
            0 < cx < 1 and 0 < cy < 1 and
            0 < w <= 1 and 0 < h <= 1)

def is_blurry(img_path):
    try:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None: return True
        return cv2.Laplacian(img, cv2.CV_64F).var() < BLUR_THRESHOLD
    except:
        return True

def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def make_full_image_label(img_path, cls_id):
    """
    For folder-based datasets (no bounding box labels),
    create a label that covers 80% of image centre.
    cx=0.5, cy=0.5, w=0.8, h=0.8
    """
    return [(cls_id, 0.5, 0.5, 0.8, 0.8)]

# ─── MAIN ─────────────────────────────────────────────────────
def main():
    print("\n" + "="*65)
    print("  UAV PROJECT — DATASET MERGER")
    print("="*65)

    for split in ["train","val","test"]:
        os.makedirs(os.path.join(OUTPUT_DIR,"images",split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR,"labels",split), exist_ok=True)

    all_samples = []

    print("\n[1/4] Collecting images from all datasets...")

    for ds in DATASETS:
        name  = ds["name"]
        path  = ds["path"]
        fmt   = ds["format"]
        cmap  = ds["class_map"]

        if not os.path.exists(path):
            print(f"\n  [SKIP] {name} — not found: {path}")
            continue

        print(f"\n  Processing: {name}")

        # ── FOLDER FORMAT (Mendeley / DUT) ────────────────────
        # These datasets have class subfolders like Birds/ Drones/
        # No bounding box labels — we assign whole-image boxes
        if fmt == "folders":
            accepted = 0
            subdirs = [d for d in os.listdir(path)
                       if os.path.isdir(os.path.join(path, d))]
            print(f"  Subfolders found: {subdirs}")

            for subfolder in subdirs:
                subfolder_lower = subfolder.lower()
                cls_id = None
                for key, val in cmap.items():
                    if key.lower() in subfolder_lower:
                        cls_id = val
                        break

                if cls_id is None:
                    print(f"  [SKIP subfolder] {subfolder} — no class match")
                    continue

                sub_path = os.path.join(path, subfolder)
                images   = find_images(sub_path)
                print(f"  {subfolder} → class {cls_id} ({CLASS_NAMES[cls_id]}): {len(images)} images")

                for img_path in images:
                    labels = make_full_image_label(img_path, cls_id)
                    all_samples.append((img_path, labels, name))
                    accepted += 1

            print(f"  Accepted: {accepted}")

        # ── YOLO FORMAT (Kaggle / Drone_vs_Bird) ──────────────
        elif fmt == "yolo":
            images   = find_images(path)
            accepted = 0
            print(f"  Images found: {len(images)}")

            for img_path in images:
                lp     = yolo_label_path(img_path)
                labels = read_yolo_labels(lp)

                remapped = []
                for (cls, cx, cy, w, h) in labels:
                    new_cls = cmap.get(cls)
                    if new_cls is not None and box_valid(cx, cy, w, h):
                        remapped.append((new_cls, cx, cy, w, h))

                if remapped:
                    all_samples.append((img_path, remapped, name))
                    accepted += 1

            print(f"  Accepted: {accepted}")

    print(f"\n  Total before cleaning: {len(all_samples)}")

    # ── CLEAN ─────────────────────────────────────────────────
    print("\n[2/4] Cleaning — blur + duplicate removal...")
    clean_samples = []
    seen_md5      = set()
    seen_phash    = []
    skip_blur     = 0
    skip_dup      = 0

    for (img_path, labels, source) in tqdm(all_samples, desc="  Cleaning"):
        if is_blurry(img_path):
            skip_blur += 1
            continue
        h = md5(img_path)
        if h in seen_md5:
            skip_dup += 1
            continue
        seen_md5.add(h)
        if PHASH_AVAILABLE:
            try:
                ph = imagehash.phash(Image.open(img_path))
                if any(abs(ph - e) < PHASH_THRESHOLD for e in seen_phash):
                    skip_dup += 1
                    continue
                seen_phash.append(ph)
            except:
                pass
        clean_samples.append((img_path, labels, source))

    print(f"  Removed blurry    : {skip_blur}")
    print(f"  Removed duplicates: {skip_dup}")
    print(f"  Clean samples     : {len(clean_samples)}")

    # ── SPLIT ─────────────────────────────────────────────────
    print("\n[3/4] Splitting train / val / test...")
    random.seed(42)
    random.shuffle(clean_samples)
    n       = len(clean_samples)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    splits  = {
        "train": clean_samples[:n_train],
        "val"  : clean_samples[n_train:n_train+n_val],
        "test" : clean_samples[n_train+n_val:]
    }
    for s, samp in splits.items():
        print(f"  {s:5s}: {len(samp)}")

    # ── COPY ──────────────────────────────────────────────────
    print("\n[4/4] Copying files to final_merged...")
    class_counts = defaultdict(int)
    counter      = 0

    for split, samples in splits.items():
        img_out = os.path.join(OUTPUT_DIR, "images", split)
        lbl_out = os.path.join(OUTPUT_DIR, "labels", split)
        for (img_path, labels, source) in tqdm(samples, desc=f"  {split}"):
            ext      = Path(img_path).suffix.lower()
            if ext not in [".jpg",".jpeg",".png"]:
                ext = ".jpg"
            new_name = f"{counter:07d}{ext}"
            counter += 1
            try:
                shutil.copy2(img_path, os.path.join(img_out, new_name))
                with open(os.path.join(lbl_out, f"{Path(new_name).stem}.txt"), "w") as f:
                    for (cls, cx, cy, w, h) in labels:
                        f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                        class_counts[cls] += 1
            except Exception as e:
                print(f"  [ERROR] {img_path}: {e}")

    # ── data.yaml ─────────────────────────────────────────────
    yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {OUTPUT_DIR}\n")
        f.write(f"train: images/train\n")
        f.write(f"val:   images/val\n")
        f.write(f"test:  images/test\n\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write(f"names: {CLASS_NAMES}\n")

    # ── REPORT ────────────────────────────────────────────────
    total = sum(class_counts.values())
    print("\n" + "="*65)
    print("  MERGE COMPLETE — FINAL REPORT")
    print("="*65)
    print(f"  Output folder : {OUTPUT_DIR}")
    print(f"  Total images  : {counter}")
    print(f"  Train         : {len(splits['train'])}")
    print(f"  Val           : {len(splits['val'])}")
    print(f"  Test          : {len(splits['test'])}")
    print(f"\n  Class distribution:")
    for cls_id, cname in enumerate(CLASS_NAMES):
        count = class_counts.get(cls_id, 0)
        pct   = count/total*100 if total > 0 else 0
        bar   = "█" * int(pct/2)
        print(f"    [{cls_id}] {cname:10s}: {count:6d} ({pct:.1f}%) {bar}")

    drone_pct = class_counts.get(0,0)/total*100 if total > 0 else 0
    bird_pct  = class_counts.get(1,0)/total*100 if total > 0 else 0
    print(f"\n  Balance check:")
    if 50 <= drone_pct <= 75:
        print("  [GOOD] Class balance is within range.")
    elif drone_pct > 80:
        print("  [WARNING] Too many drones. Consider adding more bird images.")
    else:
        print("  [OK] Acceptable balance.")

    print(f"\n  data.yaml: {yaml_path}")
    print(f"\n  Next: run step3_verify.py")
    print(f"  Then: upload final_merged/ to Google Drive")
    print("="*65+"\n")

if __name__ == "__main__":
    main()