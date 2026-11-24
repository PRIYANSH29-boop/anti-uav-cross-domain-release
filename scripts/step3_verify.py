"""
STEP 3 — Dataset Verifier
Run after step2_merge.py to confirm everything is correct.
Usage: python step3_verify.py
"""

import os, glob, random
from collections import defaultdict
from pathlib import Path

BASE       = os.path.join(os.path.expanduser("~"), "Desktop", "UAV_PROJECT")
OUTPUT_DIR = os.path.join(BASE, "datasets", "final_merged")
CLASS_NAMES= ["drone", "bird"]

def check_label(label_path):
    issues = []
    try:
        with open(label_path, errors="ignore") as f:
            lines = f.readlines()
        if not lines:
            return False, ["empty file"]
        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) != 5:
                issues.append(f"line {i+1}: need 5 values, got {len(parts)}")
                continue
            try:
                cls = int(parts[0])
                cx, cy, w, h = [float(x) for x in parts[1:]]
                if cls < 0 or cls >= len(CLASS_NAMES):
                    issues.append(f"line {i+1}: invalid class {cls}")
                if not (0 < cx < 1 and 0 < cy < 1):
                    issues.append(f"line {i+1}: centre out of range")
                if not (0 < w <= 1 and 0 < h <= 1):
                    issues.append(f"line {i+1}: box size invalid")
            except:
                issues.append(f"line {i+1}: bad values")
        return len(issues) == 0, issues
    except Exception as e:
        return False, [str(e)]

print("\n" + "="*65)
print("  UAV PROJECT — DATASET VERIFICATION REPORT")
print("="*65)

class_counts = defaultdict(int)
bad_labels   = []
total_images = 0
total_miss   = 0

for split in ["train", "val", "test"]:
    img_dir = os.path.join(OUTPUT_DIR, "images", split)
    lbl_dir = os.path.join(OUTPUT_DIR, "labels", split)

    if not os.path.exists(img_dir):
        print(f"\n  [MISSING] {img_dir}")
        print("  Run step2_merge.py first.")
        continue

    images = (glob.glob(os.path.join(img_dir,"*.jpg")) +
              glob.glob(os.path.join(img_dir,"*.jpeg")) +
              glob.glob(os.path.join(img_dir,"*.png")))

    miss         = 0
    split_counts = defaultdict(int)

    for img in images:
        lbl = os.path.join(lbl_dir, Path(img).stem + ".txt")
        if not os.path.exists(lbl):
            miss += 1
            continue
        valid, issues = check_label(lbl)
        if not valid:
            bad_labels.append((lbl, issues))
        with open(lbl, errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    try:
                        cls = int(parts[0])
                        split_counts[cls] += 1
                        class_counts[cls] += 1
                    except: pass

    total_images += len(images)
    total_miss   += miss

    print(f"\n  [{split.upper()}]")
    print(f"    Images        : {len(images)}")
    print(f"    Missing labels: {miss}" + (" [WARNING]" if miss else " [OK]"))
    for cls_id, cname in enumerate(CLASS_NAMES):
        print(f"    {cname:10s}  : {split_counts.get(cls_id,0)} annotations")

total_ann = sum(class_counts.values())
print(f"\n{'─'*65}")
print(f"  OVERALL SUMMARY")
print(f"{'─'*65}")
print(f"  Total images     : {total_images}")
print(f"  Total annotations: {total_ann}")
print(f"  Missing labels   : {total_miss}")

print(f"\n  Class balance:")
for cls_id, cname in enumerate(CLASS_NAMES):
    count  = class_counts.get(cls_id, 0)
    pct    = count/total_ann*100 if total_ann > 0 else 0
    bar    = "█" * int(pct/2)
    if cls_id == 0:
        status = "[GOOD]" if 50 <= pct <= 75 else "[CHECK — add more bird images]"
    else:
        status = "[GOOD]" if 25 <= pct <= 50 else "[CHECK — add more bird images]"
    print(f"    [{cls_id}] {cname:10s}: {count:6d} ({pct:.1f}%) {bar} {status}")

yaml = os.path.join(OUTPUT_DIR, "data.yaml")
print(f"\n  data.yaml : {'FOUND [OK]' if os.path.exists(yaml) else 'MISSING [WARNING]'}")

if os.path.exists(yaml):
    with open(yaml) as f:
        print(f"  Contents  :")
        for line in f:
            print(f"    {line}", end="")

if bad_labels:
    print(f"\n  Bad label files: {len(bad_labels)}")
    for path, issues in bad_labels[:3]:
        print(f"    {os.path.basename(path)}: {issues[0]}")
else:
    print(f"\n  All labels valid [OK]")

print(f"\n{'='*65}")
if total_miss == 0 and not bad_labels and total_images > 0:
    print("  DATASET IS READY FOR GOOGLE DRIVE UPLOAD AND TRAINING")
    print(f"\n  Upload this folder to Google Drive:")
    print(f"  {OUTPUT_DIR}")
    print(f"\n  Then open drone_detection_colab.ipynb in Google Colab")
else:
    print("  ISSUES FOUND — check warnings above before training")
print("="*65+"\n")