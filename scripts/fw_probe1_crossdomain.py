"""
Cross-domain probe: EfficientNetB0 type-classifier on novel Roboflow fixed-wing drones.
Tests: (1) FW classification generalises to unseen FW, (2) does "unknown" class fire.
"""

import os, sys, json, csv, statistics
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms, models

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))

# Paths
FW_DATASET = ROOT / "datasets" / "fixedwing"
MODEL_PATH = ROOT / "models" / "efficientnetb0_drone_best.pth"
TRAIN_CROPS = ROOT / "_archive_pre_session10" / "datasets" / "drone_type_crops" / "train"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {0: "fixed_wing", 1: "rotary_wing", 2: "unknown"}
INPUT_SIZE = 224

# ──────────────────────── STEP 0: DATA GATE ────────────────────────

def parse_yolo_labels(dataset_root):
    """Parse all YOLO labels across train/valid/test, compute bbox pixel sizes."""
    records = []
    for split in ["train", "valid", "test"]:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.exists():
            continue
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            stem = lbl_file.stem
            img_file = None
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = img_dir / (stem + ext)
                if candidate.exists():
                    img_file = candidate
                    break
            if img_file is None:
                continue
            try:
                img = Image.open(img_file)
                W, H = img.size
            except Exception:
                continue
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    abs_w = bw * W
                    abs_h = bh * H
                    max_side = max(abs_w, abs_h)
                    records.append({
                        "split": split,
                        "image": img_file.name,
                        "img_path": str(img_file),
                        "label_path": str(lbl_file),
                        "class_id": cls_id,
                        "cx": cx, "cy": cy, "bw": bw, "bh": bh,
                        "abs_w": abs_w, "abs_h": abs_h,
                        "max_side": max_side,
                        "img_W": W, "img_H": H,
                    })
    return records


def step0_gate(records):
    """Bbox size distribution and gate check."""
    print("=" * 70)
    print("STEP 0 — DATA FORMAT & SIZE GATE")
    print("=" * 70)

    # Dataset format
    print(f"\nFormat: YOLO (data.yaml + train/valid/test labels)")

    # Unique images per split
    splits = Counter(r["split"] for r in records)
    unique_imgs = {}
    for split in ["train", "valid", "test"]:
        unique_imgs[split] = len(set(r["image"] for r in records if r["split"] == split))

    total_images = sum(unique_imgs.values())
    total_boxes = len(records)
    class_ids = set(r["class_id"] for r in records)

    print(f"Total images (with annotations): {total_images} (train={unique_imgs.get('train',0)}, valid={unique_imgs.get('valid',0)}, test={unique_imgs.get('test',0)})")
    print(f"Total annotated boxes: {total_boxes}")
    print(f"Class IDs in dataset: {sorted(class_ids)} -> class names from data.yaml: ['fixed-UAV']")

    # Bbox size distribution
    max_sides = [r["max_side"] for r in records]
    min_s = min(max_sides)
    med_s = statistics.median(max_sides)
    mean_s = statistics.mean(max_sides)
    max_s = max(max_sides)

    bucket_lt20 = sum(1 for s in max_sides if s < 20)
    bucket_20_49 = sum(1 for s in max_sides if 20 <= s < 50)
    bucket_50_99 = sum(1 for s in max_sides if 50 <= s < 100)
    bucket_100p = sum(1 for s in max_sides if s >= 100)

    n = len(max_sides)
    print(f"\nBbox size distribution (max-side px):")
    print(f"  min={min_s:.1f}  median={med_s:.1f}  mean={mean_s:.1f}  max={max_s:.1f}")
    print(f"  <20px:    {bucket_lt20:4d} ({100*bucket_lt20/n:.1f}%)")
    print(f"  20-49px:  {bucket_20_49:4d} ({100*bucket_20_49/n:.1f}%)")
    print(f"  50-99px:  {bucket_50_99:4d} ({100*bucket_50_99/n:.1f}%)")
    print(f"  100+px:   {bucket_100p:4d} ({100*bucket_100p/n:.1f}%)")

    # Gate check
    sub50 = bucket_lt20 + bucket_20_49
    pct_sub50 = 100 * sub50 / n
    pct_ge50 = 100 - pct_sub50

    gate_pass = (med_s >= 50) and (pct_sub50 <= 70)

    print(f"\n  Sub-50px total: {sub50} ({pct_sub50:.1f}%)")
    print(f"  >=50px total:   {n - sub50} ({pct_ge50:.1f}%)")

    if not gate_pass:
        if med_s < 50:
            print(f"\n*** GATE FAILED: median bbox {med_s:.1f}px < 50px ***")
        if pct_sub50 > 70:
            print(f"\n*** GATE FAILED: {pct_sub50:.1f}% sub-50px (>70% threshold) ***")
        print("Data unusable for type-probe (same speck problem as AOT). STOPPING.")
        return False, records
    else:
        print(f"\n>>> GATE PASSED: median={med_s:.1f}px, {pct_ge50:.1f}% >=50px — readable airframes")
        return True, records


# ──────────────────────── STEP 1: pHASH LEAK CHECK ────────────────────────

def compute_phash(img, hash_size=8):
    """Compute perceptual hash of a PIL image."""
    img = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.array(img, dtype=np.float64)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten()


def hamming_distance(h1, h2):
    return np.sum(h1 != h2)


def crop_bbox(img_path, cx, cy, bw, bh, img_W, img_H, pad_frac=0.10):
    """Crop bbox with padding from image."""
    img = Image.open(img_path).convert("RGB")
    x_center = cx * img_W
    y_center = cy * img_H
    w = bw * img_W
    h = bh * img_H

    pad_w = w * pad_frac
    pad_h = h * pad_frac

    x1 = max(0, int(x_center - w/2 - pad_w))
    y1 = max(0, int(y_center - h/2 - pad_h))
    x2 = min(img_W, int(x_center + w/2 + pad_w))
    y2 = min(img_H, int(y_center + h/2 + pad_h))

    return img.crop((x1, y1, x2, y2))


def step1_leak_check(records):
    """pHash all fixedwing crops vs training set crops."""
    print("\n" + "=" * 70)
    print("STEP 1 — pHASH LEAK CHECK")
    print("=" * 70)

    # Hash training crops
    print("\nHashing training crops...")
    train_hashes = []
    for class_dir in ["fixed_wing", "rotary_wing"]:
        d = TRAIN_CROPS / class_dir
        if not d.exists():
            print(f"  WARNING: {d} not found")
            continue
        files = sorted(d.glob("*.*"))
        print(f"  {class_dir}: {len(files)} files")
        for f in files:
            try:
                img = Image.open(f).convert("RGB")
                h = compute_phash(img)
                train_hashes.append((str(f), h))
            except Exception:
                pass

    print(f"  Total training hashes: {len(train_hashes)}")

    # Crop and hash fixedwing dataset boxes
    print("\nCropping and hashing fixedwing dataset boxes...")
    novel_records = []
    leaked_records = []

    for i, rec in enumerate(records):
        try:
            crop = crop_bbox(
                rec["img_path"], rec["cx"], rec["cy"],
                rec["bw"], rec["bh"], rec["img_W"], rec["img_H"]
            )
            probe_hash = compute_phash(crop)
        except Exception as e:
            print(f"  Skip {rec['image']}: {e}")
            continue

        # Check against all training hashes
        is_dup = False
        min_dist = 999
        closest_train = ""
        for train_path, train_h in train_hashes:
            dist = hamming_distance(probe_hash, train_h)
            if dist < min_dist:
                min_dist = dist
                closest_train = train_path
            if dist <= 5:
                is_dup = True
                break

        rec["crop"] = crop
        rec["phash_min_dist"] = min_dist
        rec["phash_closest"] = closest_train

        if is_dup:
            leaked_records.append(rec)
        else:
            novel_records.append(rec)

    total_checked = len(novel_records) + len(leaked_records)
    print(f"\n  Total crops checked: {total_checked}")
    print(f"  Near-duplicates (hamming<=5): {len(leaked_records)} ({100*len(leaked_records)/max(total_checked,1):.1f}%)")
    print(f"  Novel (genuinely unseen): {len(novel_records)} ({100*len(novel_records)/max(total_checked,1):.1f}%)")

    # Gate
    if total_checked > 0 and len(leaked_records) / total_checked > 0.50:
        print(f"\n*** GATE FAILED: {100*len(leaked_records)/total_checked:.1f}% are near-dups — recycled data, probe worthless. STOPPING. ***")
        return False, novel_records, leaked_records

    print(f"\n>>> GATE PASSED: {len(novel_records)} novel crops for classification")
    return True, novel_records, leaked_records


# ──────────────────────── STEP 2: CLASSIFY ────────────────────────

def load_classifier():
    """Load EfficientNetB0 with 3-class head."""
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.3),
        torch.nn.Linear(in_features, 256),
        torch.nn.ReLU(),
        torch.nn.Dropout(p=0.2),
        torch.nn.Linear(256, 3),
    )
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


def step2_classify(novel_records):
    """Crop, resize, classify all novel FW boxes."""
    print("\n" + "=" * 70)
    print("STEP 2 — CROP + CLASSIFY")
    print("=" * 70)

    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    print(f"\nInput size: {INPUT_SIZE}x{INPUT_SIZE} (confirmed from pipeline.py)")
    print(f"Loading model: {MODEL_PATH}")
    model = load_classifier()
    print(f"Model loaded. Classes: {CLASS_NAMES}")

    results = []
    pred_counter = Counter()
    confidences = {0: [], 1: [], 2: []}
    all_confs = []

    for rec in novel_records:
        crop = rec.get("crop")
        if crop is None:
            try:
                crop = crop_bbox(
                    rec["img_path"], rec["cx"], rec["cy"],
                    rec["bw"], rec["bh"], rec["img_W"], rec["img_H"]
                )
            except Exception:
                continue

        tensor = transform(crop).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).squeeze()

        pred_class = probs.argmax().item()
        pred_name = CLASS_NAMES[pred_class]
        conf = probs[pred_class].item()

        pred_counter[pred_name] += 1
        confidences[pred_class].append(conf)
        all_confs.append(conf)

        results.append({
            "image": rec["image"],
            "split": rec["split"],
            "bbox": f"{rec['cx']:.4f},{rec['cy']:.4f},{rec['bw']:.4f},{rec['bh']:.4f}",
            "max_side_px": round(rec["max_side"], 1),
            "pred_class": pred_class,
            "pred_name": pred_name,
            "confidence": round(conf, 4),
            "prob_fw": round(probs[0].item(), 4),
            "prob_rw": round(probs[1].item(), 4),
            "prob_unk": round(probs[2].item(), 4),
            "phash_min_dist": rec.get("phash_min_dist", -1),
        })

    total = sum(pred_counter.values())
    print(f"\nClassified {total} novel fixed-wing crops:")
    print(f"  Ground truth: ALL should be fixed_wing")
    print(f"\n  Prediction distribution:")
    for cls_name in ["fixed_wing", "rotary_wing", "unknown"]:
        count = pred_counter.get(cls_name, 0)
        pct = 100 * count / max(total, 1)
        print(f"    {cls_name:15s}: {count:4d} ({pct:.1f}%)")

    print(f"\n  Did 'unknown' fire? {'YES' if pred_counter.get('unknown', 0) > 0 else 'NO'} (count={pred_counter.get('unknown', 0)})")

    print(f"\n  Confidence distribution (all predictions):")
    if all_confs:
        print(f"    min={min(all_confs):.4f}  median={statistics.median(all_confs):.4f}  mean={statistics.mean(all_confs):.4f}  max={max(all_confs):.4f}")

    for cls_id, cls_name in CLASS_NAMES.items():
        if confidences[cls_id]:
            c = confidences[cls_id]
            print(f"    {cls_name:15s}: min={min(c):.4f} med={statistics.median(c):.4f} mean={statistics.mean(c):.4f} max={max(c):.4f} (n={len(c)})")

    return results, pred_counter, total


# ──────────────────────── STEP 3: VERDICT ────────────────────────

def step3_verdict(pred_counter, total, leaked_count):
    print("\n" + "=" * 70)
    print("STEP 3 — VERDICT")
    print("=" * 70)

    fw_count = pred_counter.get("fixed_wing", 0)
    rw_count = pred_counter.get("rotary_wing", 0)
    unk_count = pred_counter.get("unknown", 0)

    fw_recall = 100 * fw_count / max(total, 1)

    print(f"\n  In-domain FW recall (training eval): 100% (on 2 sub-types)")
    print(f"  Cross-domain FW recall (this probe): {fw_recall:.1f}% ({fw_count}/{total})")
    print(f"  Misclassified as RW: {rw_count} ({100*rw_count/max(total,1):.1f}%)")
    print(f"  Misclassified as unknown: {unk_count} ({100*unk_count/max(total,1):.1f}%)")
    print(f"  Leaked/dropped crops: {leaked_count}")

    if rw_count > fw_count:
        print(f"\n  FINDING: Novel FW mostly -> RW. Confirms majority-bias default + unknown-never-fires.")
    elif fw_count > rw_count:
        print(f"\n  FINDING: Novel FW mostly -> FW. Fixed-wing concept generalises better than expected.")
    else:
        print(f"\n  FINDING: Even split between FW/RW predictions.")

    if unk_count == 0:
        print(f"  FINDING: 'unknown' class NEVER fired (0/{total}). Confirms untrained class is dead.")
    else:
        print(f"  FINDING: 'unknown' class fired {unk_count} times — surprising for an untrained class.")

    print(f"\n  Note: Dataset source is 'Chongqing University' Roboflow project ('fixed-UAV').")
    print(f"  Single class — no sub-type labels (delta/flying-wing/conventional not annotated).")


# ──────────────────────── MAIN ────────────────────────

def main():
    print("Cross-Domain Probe: EfficientNetB0 on Novel Fixed-Wing Drones")
    print("=" * 70)

    # STEP 0
    records = parse_yolo_labels(FW_DATASET)
    if not records:
        print("ERROR: No annotated boxes found in dataset. Exiting.")
        return

    gate0_pass, records = step0_gate(records)
    if not gate0_pass:
        # Save partial results
        result_json = {
            "step0_gate": "FAILED",
            "reason": "bbox too small for classification",
            "total_boxes": len(records),
            "median_max_side": statistics.median([r["max_side"] for r in records]),
        }
        with open(OUTPUT_DIR / "efficientnetb0_fw_probe1.json", "w") as f:
            json.dump(result_json, f, indent=2)
        return

    # STEP 1
    gate1_pass, novel_records, leaked_records = step1_leak_check(records)
    if not gate1_pass:
        result_json = {
            "step0_gate": "PASSED",
            "step1_gate": "FAILED",
            "reason": "too many near-duplicates of training data",
            "total_boxes": len(records),
            "leaked": len(leaked_records),
            "novel": len(novel_records),
        }
        with open(OUTPUT_DIR / "efficientnetb0_fw_probe1.json", "w") as f:
            json.dump(result_json, f, indent=2)
        return

    # STEP 2
    results, pred_counter, total = step2_classify(novel_records)

    # STEP 3
    step3_verdict(pred_counter, total, len(leaked_records))

    # Save outputs
    fw_count = pred_counter.get("fixed_wing", 0)
    rw_count = pred_counter.get("rotary_wing", 0)
    unk_count = pred_counter.get("unknown", 0)

    all_confs = [r["confidence"] for r in results]

    result_json = {
        "probe": "efficientnetb0_fw_probe1",
        "date": "2026-05-26",
        "model": str(MODEL_PATH),
        "dataset": "datasets/fixedwing (Roboflow 'fixed-UAV', Chongqing Univ.)",
        "dataset_format": "YOLO",
        "dataset_classes": ["fixed-UAV"],
        "step0_gate": "PASSED",
        "step0_total_images": len(set(r["image"] for r in records)),
        "step0_total_boxes": len(records),
        "step0_bbox_stats": {
            "min_max_side": round(min(r["max_side"] for r in records), 1),
            "median_max_side": round(statistics.median([r["max_side"] for r in records]), 1),
            "mean_max_side": round(statistics.mean([r["max_side"] for r in records]), 1),
            "max_max_side": round(max(r["max_side"] for r in records), 1),
        },
        "step1_gate": "PASSED",
        "step1_leaked": len(leaked_records),
        "step1_novel": len(novel_records),
        "step2_total_classified": total,
        "step2_predictions": {
            "fixed_wing": fw_count,
            "rotary_wing": rw_count,
            "unknown": unk_count,
        },
        "step2_fw_recall": round(100 * fw_count / max(total, 1), 2),
        "step2_unknown_fired": unk_count > 0,
        "step2_confidence_stats": {
            "min": round(min(all_confs), 4) if all_confs else None,
            "median": round(statistics.median(all_confs), 4) if all_confs else None,
            "mean": round(statistics.mean(all_confs), 4) if all_confs else None,
            "max": round(max(all_confs), 4) if all_confs else None,
        },
        "step3_verdict": (
            "FW generalises" if fw_count > rw_count else
            "majority-bias to RW" if rw_count > fw_count else
            "even split"
        ),
        "step3_unknown_dead": unk_count == 0,
    }

    json_path = OUTPUT_DIR / "efficientnetb0_fw_probe1.json"
    with open(json_path, "w") as f:
        json.dump(result_json, f, indent=2)
    print(f"\nSaved: {json_path}")

    csv_path = OUTPUT_DIR / "efficientnetb0_fw_probe1_crops.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image", "split", "bbox", "max_side_px",
            "pred_class", "pred_name", "confidence",
            "prob_fw", "prob_rw", "prob_unk", "phash_min_dist",
        ])
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
