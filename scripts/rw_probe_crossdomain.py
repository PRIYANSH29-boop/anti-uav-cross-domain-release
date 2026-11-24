"""
Cross-domain probe: EfficientNetB0 type-classifier on novel rotary-wing drones.
Matching experiment to the FW probe — tests discrimination vs FW-bias.
"""

import os, sys, json, csv, statistics, time
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms, models

P = lambda *a, **kw: print(*a, **kw, flush=True)

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))

MODEL_PATH = ROOT / "models" / "efficientnetb0_drone_best.pth"
TRAIN_CROPS = ROOT / "_archive_pre_session10" / "datasets" / "drone_type_crops" / "train"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CLASS_NAMES = {0: "fixed_wing", 1: "rotary_wing", 2: "unknown"}
INPUT_SIZE = 224

# Candidate RW datasets — ordered smallest first for speed
CANDIDATES = [
    {
        "name": "halmstad_v_yolo",
        "path": ROOT / "datasets" / "halmstad_v_yolo",
        "splits": ["all"],
        "desc": "Halmstad visible — DJI quadcopter surveillance (~2.2k images)",
    },
    {
        "name": "tib_net_yolo",
        "path": ROOT / "datasets" / "tib_net_yolo",
        "splits": ["train", "val", "test"],
        "desc": "TIB-Net — quadcopter detection dataset (~2.8k images)",
    },
    {
        "name": "det_fly_yolo",
        "path": ROOT / "datasets" / "det_fly_yolo",
        "splits": ["train", "val", "test"],
        "desc": "DetFly — quadcopter detection dataset (~9.8k images)",
    },
]


def parse_yolo_labels(dataset_path, splits):
    records = []
    for split in splits:
        img_dir = dataset_path / split / "images"
        lbl_dir = dataset_path / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        lbl_files = sorted(lbl_dir.glob("*.txt"))
        for i, lbl_file in enumerate(lbl_files):
            if (i + 1) % 500 == 0:
                P(f"    ... parsed {i+1}/{len(lbl_files)} labels")
            stem = lbl_file.stem
            img_file = None
            for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
                candidate = img_dir / (stem + ext)
                if candidate.exists():
                    img_file = candidate
                    break
            if img_file is None:
                continue
            try:
                with Image.open(img_file) as img:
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
                        "class_id": cls_id,
                        "cx": cx, "cy": cy, "bw": bw, "bh": bh,
                        "abs_w": abs_w, "abs_h": abs_h,
                        "max_side": max_side,
                        "img_W": W, "img_H": H,
                    })
    return records


def compute_phash(img, hash_size=8):
    img = img.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.array(img, dtype=np.float64)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten().astype(np.uint8)


def crop_bbox(img_path, cx, cy, bw, bh, img_W, img_H, pad_frac=0.10):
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


def load_classifier():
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


def main():
    P("Cross-Domain Probe: EfficientNetB0 on Novel Rotary-Wing Drones")
    P("=" * 70)

    # ──── STEP 0: Find + Gate (process one dataset at a time) ────
    P("\n" + "=" * 70)
    P("STEP 0 — FIND NOVEL RW DATASET & SIZE GATE")
    P("=" * 70)

    chosen = None
    chosen_records = None
    chosen_stats = None

    for cand in CANDIDATES:
        P(f"\n  Candidate: {cand['name']} — {cand['desc']}")
        if not cand["path"].exists():
            P(f"    NOT FOUND, skip")
            continue

        t0 = time.time()
        records = parse_yolo_labels(cand["path"], cand["splits"])
        P(f"    Parsed in {time.time()-t0:.1f}s")

        if not records:
            P(f"    No annotations, skip")
            continue

        max_sides = [r["max_side"] for r in records]
        n = len(max_sides)
        unique_imgs = len(set(r["image"] for r in records))
        med = statistics.median(max_sides)
        mn = statistics.mean(max_sides)

        lt20 = sum(1 for s in max_sides if s < 20)
        b20_49 = sum(1 for s in max_sides if 20 <= s < 50)
        b50_99 = sum(1 for s in max_sides if 50 <= s < 100)
        b100p = sum(1 for s in max_sides if s >= 100)
        ge50 = b50_99 + b100p
        pct_ge50 = 100 * ge50 / n

        P(f"    Images: {unique_imgs}, Boxes: {n}")
        P(f"    Max-side: min={min(max_sides):.1f} med={med:.1f} mean={mn:.1f} max={max(max_sides):.1f}")
        P(f"    <20: {lt20} | 20-49: {b20_49} | 50-99: {b50_99} | 100+: {b100p}")
        P(f"    >=50px: {ge50} ({pct_ge50:.1f}%)")

        gate_pass = (med >= 50) and ((lt20 + b20_49) / n <= 0.70)

        if gate_pass:
            P(f"    >>> GATE PASS — using this dataset")
            chosen = cand
            chosen_records = records
            chosen_stats = {
                "total_boxes": n, "unique_images": unique_imgs,
                "min": round(min(max_sides), 1), "median": round(med, 1),
                "mean": round(mn, 1), "max": round(max(max_sides), 1),
                "lt20": lt20, "b20_49": b20_49, "b50_99": b50_99, "b100p": b100p,
                "pct_ge50": round(pct_ge50, 1), "gate_pass": True,
            }
            break
        else:
            # Try filtering to >=50px
            filtered = [r for r in records if r["max_side"] >= 50]
            if len(filtered) >= 30:
                P(f"    Gate FAIL (median {med:.1f}px) but {len(filtered)} boxes >=50px — using filtered subset")
                chosen = cand
                chosen_records = filtered
                chosen_stats = {
                    "total_boxes": n, "unique_images": unique_imgs,
                    "filtered_boxes": len(filtered),
                    "min": round(min(max_sides), 1), "median": round(med, 1),
                    "mean": round(mn, 1), "max": round(max(max_sides), 1),
                    "lt20": lt20, "b20_49": b20_49, "b50_99": b50_99, "b100p": b100p,
                    "pct_ge50": round(pct_ge50, 1), "gate_pass": False,
                    "gate_pass_filtered": True,
                }
                break
            else:
                P(f"    Gate FAIL — only {len(filtered)} boxes >=50px, too few. Next candidate.")

    if chosen is None:
        P("\n*** ALL CANDIDATES FAILED SIZE GATE ***")
        P("Data unusable for type-probe (speck problem). STOPPING.")
        P("User must download a rotary-wing dataset with close-up drone images.")
        result_json = {
            "probe": "efficientnetb0_rw_probe",
            "step0": "ALL_FAILED",
            "reason": "all candidate RW datasets contain detection specks, not classification-readable airframes",
            "candidates_checked": [c["name"] for c in CANDIDATES],
        }
        with open(OUTPUT_DIR / "efficientnetb0_rw_probe.json", "w") as f:
            json.dump(result_json, f, indent=2)
        P(f"Saved: {OUTPUT_DIR / 'efficientnetb0_rw_probe.json'}")
        return

    P(f"\n  Selected: {chosen['name']} with {len(chosen_records)} boxes for probe")

    # ──── STEP 1 (originally STEP 2): pHASH LEAK CHECK ────
    P("\n" + "=" * 70)
    P("STEP 1 — pHASH LEAK CHECK")
    P("=" * 70)

    P("\nBuilding training hash matrix...")
    train_hashes_list = []
    for class_dir in ["fixed_wing", "rotary_wing"]:
        d = TRAIN_CROPS / class_dir
        if not d.exists():
            P(f"  WARNING: {d} not found")
            continue
        files = sorted(d.glob("*.*"))
        P(f"  {class_dir}: {len(files)} files")
        for f in files:
            try:
                with Image.open(f) as img:
                    img = img.convert("RGB")
                    h = compute_phash(img)
                    train_hashes_list.append(h)
            except Exception:
                pass

    P(f"  Total training hashes: {len(train_hashes_list)}")
    # Stack into matrix for vectorized comparison
    train_matrix = np.stack(train_hashes_list)  # shape (M, 64)

    P(f"\nCropping and checking {len(chosen_records)} boxes...")
    novel_records = []
    leaked_records = []
    errors = 0

    for i, rec in enumerate(chosen_records):
        if (i + 1) % 200 == 0:
            P(f"  ... {i+1}/{len(chosen_records)}")
        try:
            crop = crop_bbox(
                rec["img_path"], rec["cx"], rec["cy"],
                rec["bw"], rec["bh"], rec["img_W"], rec["img_H"]
            )
            probe_hash = compute_phash(crop)
        except Exception:
            errors += 1
            continue

        # Vectorized hamming: compare against all training hashes at once
        dists = np.sum(probe_hash[np.newaxis, :] != train_matrix, axis=1)
        min_dist = int(dists.min())

        rec["crop"] = crop
        rec["phash_min_dist"] = min_dist

        if min_dist <= 5:
            leaked_records.append(rec)
        else:
            novel_records.append(rec)

    total_checked = len(novel_records) + len(leaked_records)
    P(f"\n  Checked: {total_checked} (errors: {errors})")
    P(f"  Near-dups (hamming<=5): {len(leaked_records)} ({100*len(leaked_records)/max(total_checked,1):.1f}%)")
    P(f"  Novel: {len(novel_records)} ({100*len(novel_records)/max(total_checked,1):.1f}%)")

    if total_checked > 0 and len(leaked_records) / total_checked > 0.50:
        P(f"\n*** GATE FAILED: >50% recycled — probe worthless. STOPPING. ***")
        result_json = {
            "probe": "efficientnetb0_rw_probe",
            "dataset": chosen["name"],
            "step0": "PASSED", "step1_gate": "FAILED",
            "reason": "too many near-duplicates",
            "leaked": len(leaked_records), "novel": len(novel_records),
        }
        with open(OUTPUT_DIR / "efficientnetb0_rw_probe.json", "w") as f:
            json.dump(result_json, f, indent=2)
        return

    P(f"\n>>> GATE PASSED: {len(novel_records)} novel crops")

    # ──── STEP 2 (originally STEP 3): CLASSIFY ────
    P("\n" + "=" * 70)
    P("STEP 2 — CROP + CLASSIFY")
    P("=" * 70)

    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    P(f"\nInput size: {INPUT_SIZE}x{INPUT_SIZE}")
    P(f"Loading model: {MODEL_PATH.name}")
    model = load_classifier()
    P(f"Model loaded. Classes: {CLASS_NAMES}")

    results = []
    pred_counter = Counter()
    confidences = {0: [], 1: [], 2: []}
    all_confs = []

    for i, rec in enumerate(novel_records):
        if (i + 1) % 200 == 0:
            P(f"  ... classified {i+1}/{len(novel_records)}")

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
    P(f"\nClassified {total} novel rotary-wing crops:")
    P(f"  Ground truth: ALL should be rotary_wing\n")
    P(f"  Prediction distribution:")
    for cls_name in ["fixed_wing", "rotary_wing", "unknown"]:
        count = pred_counter.get(cls_name, 0)
        pct = 100 * count / max(total, 1)
        P(f"    {cls_name:15s}: {count:4d} ({pct:.1f}%)")

    rw_count = pred_counter.get("rotary_wing", 0)
    rw_recall = 100 * rw_count / max(total, 1)
    P(f"\n  RW recall: {rw_recall:.1f}% ({rw_count}/{total})")
    P(f"  'unknown' fired? {'YES' if pred_counter.get('unknown', 0) > 0 else 'NO'} (count={pred_counter.get('unknown', 0)})")

    P(f"\n  Confidence stats:")
    if all_confs:
        P(f"    ALL:  min={min(all_confs):.4f} med={statistics.median(all_confs):.4f} mean={statistics.mean(all_confs):.4f} max={max(all_confs):.4f}")
    for cls_id, cls_name in CLASS_NAMES.items():
        if confidences[cls_id]:
            c = confidences[cls_id]
            P(f"    {cls_name:15s}: min={min(c):.4f} med={statistics.median(c):.4f} mean={statistics.mean(c):.4f} max={max(c):.4f} (n={len(c)})")

    # ──── STEP 3 (originally STEP 4): VERDICT ────
    P("\n" + "=" * 70)
    P("STEP 3 — VERDICT (FW-bias test)")
    P("=" * 70)

    fw_count = pred_counter.get("fixed_wing", 0)
    unk_count = pred_counter.get("unknown", 0)
    fw_probe_recall = 91.7

    P(f"\n  Cross-domain recalls side by side:")
    P(f"    FW probe:  FW recall = {fw_probe_recall}%  (421/459 novel FW -> FW)")
    P(f"    RW probe:  RW recall = {rw_recall:.1f}%  ({rw_count}/{total} novel RW -> RW)")
    P(f"    Misclassified as FW: {fw_count} ({100*fw_count/max(total,1):.1f}%)")
    P(f"    Misclassified as unknown: {unk_count} ({100*unk_count/max(total,1):.1f}%)")
    P(f"    Leaked/dropped: {len(leaked_records)}")

    if rw_recall >= 90:
        verdict = "genuine_discrimination"
        P(f"\n  VERDICT: Classifier GENUINELY DISCRIMINATES both classes cross-domain.")
        P(f"    FW {fw_probe_recall}% + RW {rw_recall:.1f}% — both high. Caveat CLOSED.")
    elif rw_recall >= 70:
        verdict = "moderate_discrimination"
        P(f"\n  VERDICT: MODERATE discrimination, some FW bias.")
        P(f"    FW {fw_probe_recall}% vs RW {rw_recall:.1f}%.")
    elif rw_recall >= 50:
        verdict = "weak_discrimination_fw_bias"
        P(f"\n  VERDICT: WEAK discrimination, FW LEAN.")
        P(f"    FW {fw_probe_recall}% vs RW {rw_recall:.1f}% — FW number was inflated.")
    else:
        verdict = "fw_biased"
        P(f"\n  VERDICT: Classifier is FW-BIASED. Novel RW mostly called FW.")
        P(f"    FW {fw_probe_recall}% vs RW {rw_recall:.1f}% — massive asymmetry.")

    if unk_count == 0:
        P(f"\n  'unknown': NEVER fired (0/{total}) — confirms FW probe finding.")
    else:
        P(f"\n  'unknown': fired {unk_count} times.")

    P(f"\n  Source: {chosen['name']} ({chosen['desc']})")
    P(f"  Single-source caveat applies.")

    # ──── SAVE ────
    all_confs_for_stats = [r["confidence"] for r in results]
    result_json = {
        "probe": "efficientnetb0_rw_probe",
        "date": "2026-05-26",
        "model": str(MODEL_PATH),
        "dataset": chosen["name"],
        "dataset_desc": chosen["desc"],
        "dataset_format": "YOLO",
        "step0_stats": chosen_stats,
        "step0_boxes_used": len(chosen_records),
        "step1_leaked": len(leaked_records),
        "step1_novel": len(novel_records),
        "step2_total_classified": total,
        "step2_predictions": {
            "fixed_wing": fw_count,
            "rotary_wing": rw_count,
            "unknown": unk_count,
        },
        "step2_rw_recall": round(rw_recall, 2),
        "step2_unknown_fired": unk_count > 0,
        "step2_confidence_stats": {
            "min": round(min(all_confs_for_stats), 4) if all_confs_for_stats else None,
            "median": round(statistics.median(all_confs_for_stats), 4) if all_confs_for_stats else None,
            "mean": round(statistics.mean(all_confs_for_stats), 4) if all_confs_for_stats else None,
            "max": round(max(all_confs_for_stats), 4) if all_confs_for_stats else None,
        },
        "step3_verdict": verdict,
        "step3_comparison": {
            "fw_probe_recall": fw_probe_recall,
            "rw_probe_recall": round(rw_recall, 2),
        },
        "step3_unknown_dead": unk_count == 0,
    }

    json_path = OUTPUT_DIR / "efficientnetb0_rw_probe.json"
    with open(json_path, "w") as f:
        json.dump(result_json, f, indent=2)
    P(f"\nSaved: {json_path}")

    csv_path = OUTPUT_DIR / "efficientnetb0_rw_probe_crops.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image", "split", "bbox", "max_side_px",
            "pred_class", "pred_name", "confidence",
            "prob_fw", "prob_rw", "prob_unk", "phash_min_dist",
        ])
        writer.writeheader()
        writer.writerows(results)
    P(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
