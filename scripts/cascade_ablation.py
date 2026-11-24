"""
Cascade ablation: does ValCNN earn its place vs detector alone?

2 configs x 2 datasets = 4 runs.
- DETECTOR-ALONE: YOLO fires, every box accepted as drone.
- FULL CASCADE: YOLO -> ValCNN veto @ threshold.

Datasets:
1. DUT drone test (final_4087_deduped_yolo/test) — measures COST (drone retention)
2. Cross-domain bird crops (valcnn/crossdomain_neg_raw) — measures BENEFIT (FP suppression)
"""

import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
YOLO_PT = ROOT / "models" / "yolo11s_combined_960_seed42_best.pt"
VALCNN_PT = ROOT / "models" / "valcnn_resnet18_best.pt"

DUT_TEST_IMGS = ROOT / "datasets" / "final_4087_deduped_yolo" / "test" / "images"
DUT_TEST_LABELS = ROOT / "datasets" / "final_4087_deduped_yolo" / "test" / "labels"

BIRD_CROPS_DIR = ROOT / "datasets" / "valcnn" / "crossdomain_neg_raw"

OUT_JSON = ROOT / "outputs" / "cascade_ablation.json"
OUT_CSV = ROOT / "outputs" / "cascade_ablation.csv"

YOLO_CONF = 0.35
YOLO_IMGSZ = 960
IOU_MATCH_THRESH = 0.5
PAD_FRAC = 0.10
VALCNN_INPUT = 128
THRESHOLDS = [0.5, 0.837]


def build_valcnn():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def load_valcnn(device):
    model = build_valcnn()
    ck = torch.load(VALCNN_PT, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model_state" in ck:
        model.load_state_dict(ck["model_state"])
    else:
        model.load_state_dict(ck)
    return model.to(device).eval()


VALCNN_TF = transforms.Compose([
    transforms.Resize((VALCNN_INPUT, VALCNN_INPUT)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def iou_xyxy(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def score_crop(model, crop_pil, device):
    t = VALCNN_TF(crop_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(t).squeeze()
        return torch.sigmoid(logit).item()


def run_drone_retention(yolo, valcnn, device):
    """Run on DUT test set: measure how many true-positive detections ValCNN retains."""
    img_files = sorted(DUT_TEST_IMGS.glob("*.jpg"))
    print(f"[DRONE SET] {len(img_files)} test images")

    records = []
    total_gt_boxes = 0
    total_detections = 0
    total_tp = 0

    for img_path in img_files:
        label_path = DUT_TEST_LABELS / (img_path.stem + ".txt")
        if not label_path.exists():
            continue

        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        # Parse GT boxes (YOLO format: class cx cy w h, normalized)
        gt_boxes = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                x1 = (cx - w / 2) * W
                y1 = (cy - h / 2) * H
                x2 = (cx + w / 2) * W
                y2 = (cy + h / 2) * H
                gt_boxes.append((x1, y1, x2, y2))
        total_gt_boxes += len(gt_boxes)

        # Run YOLO
        results = yolo(img, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, iou=0.1,
                       agnostic_nms=True, max_det=20, verbose=False)
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        total_detections += len(xyxy)

        # Match detections to GT (greedy, IoU >= 0.5)
        gt_matched = [False] * len(gt_boxes)
        for di in range(len(xyxy)):
            det = xyxy[di]
            best_iou = 0
            best_gi = -1
            for gi, gt in enumerate(gt_boxes):
                if gt_matched[gi]:
                    continue
                iou = iou_xyxy(det, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= IOU_MATCH_THRESH and best_gi >= 0:
                gt_matched[best_gi] = True
                total_tp += 1

                # Crop with padding
                x1, y1, x2, y2 = [int(v) for v in det]
                bw, bh = x2 - x1, y2 - y1
                px, py = int(bw * PAD_FRAC), int(bh * PAD_FRAC)
                cx1 = max(0, x1 - px)
                cy1 = max(0, y1 - py)
                cx2 = min(W, x2 + px)
                cy2 = min(H, y2 + py)
                crop = img.crop((cx1, cy1, cx2, cy2))

                val_score = score_crop(valcnn, crop, device)
                records.append({
                    "image": img_path.name,
                    "det_conf": float(confs[di]),
                    "iou_to_gt": round(best_iou, 4),
                    "valcnn_score": round(val_score, 6),
                })

    print(f"[DRONE SET] GT boxes: {total_gt_boxes}")
    print(f"[DRONE SET] YOLO detections (conf>={YOLO_CONF}): {total_detections}")
    print(f"[DRONE SET] True positives (IoU>={IOU_MATCH_THRESH}): {total_tp}")

    results_per_thresh = {}
    for thr in THRESHOLDS:
        survivors = sum(1 for r in records if r["valcnn_score"] >= thr)
        retention = survivors / total_tp * 100 if total_tp > 0 else 0
        killed = total_tp - survivors
        results_per_thresh[str(thr)] = {
            "threshold": thr,
            "total_tp": total_tp,
            "survivors": survivors,
            "killed": killed,
            "retention_pct": round(retention, 2),
            "cost_pct": round(100 - retention, 2),
        }
        print(f"  @ threshold {thr}: {survivors}/{total_tp} retained "
              f"({retention:.2f}%), cost={100-retention:.2f}%")

    return {
        "total_gt_boxes": total_gt_boxes,
        "total_detections": total_detections,
        "total_true_positives": total_tp,
        "per_threshold": results_per_thresh,
        "per_detection": records,
    }


def run_bird_suppression(valcnn, device):
    """Run ValCNN on cross-domain bird crops (YOLO false alarms) and measure suppression."""
    crop_files = sorted(BIRD_CROPS_DIR.glob("*.jpg"))
    print(f"\n[BIRD SET] {len(crop_files)} cross-domain bird crops (all are YOLO FPs)")

    records = []
    for cp in crop_files:
        # Parse confidence from filename (e.g., "106_106_0__det0_conf0.58.jpg")
        m = re.search(r"conf(\d+\.\d+)", cp.name)
        det_conf = float(m.group(1)) if m else 0.0

        crop = Image.open(cp).convert("RGB")
        val_score = score_crop(valcnn, crop, device)
        records.append({
            "crop_file": cp.name,
            "det_conf": det_conf,
            "valcnn_score": round(val_score, 6),
        })

    # Report for all crops and for pipeline-threshold-matched subset
    all_scores = np.array([r["valcnn_score"] for r in records])
    pipeline_mask = np.array([r["det_conf"] >= YOLO_CONF for r in records])
    pipeline_scores = all_scores[pipeline_mask]

    print(f"[BIRD SET] Crops at YOLO conf>={YOLO_CONF} (pipeline-matched): "
          f"{pipeline_mask.sum()}/{len(records)}")

    results_per_thresh = {}
    for thr in THRESHOLDS:
        # Pipeline-matched subset (primary result)
        n_total = int(pipeline_mask.sum())
        survivors = int((pipeline_scores >= thr).sum()) if n_total > 0 else 0
        suppressed = n_total - survivors
        suppression_pct = suppressed / n_total * 100 if n_total > 0 else 0

        # Full set (secondary)
        n_all = len(all_scores)
        surv_all = int((all_scores >= thr).sum())
        supp_all = n_all - surv_all
        supp_all_pct = supp_all / n_all * 100 if n_all > 0 else 0

        results_per_thresh[str(thr)] = {
            "threshold": thr,
            "pipeline_matched": {
                "n_false_alarms": n_total,
                "survivors": survivors,
                "suppressed": suppressed,
                "suppression_pct": round(suppression_pct, 2),
            },
            "full_set_conf025": {
                "n_false_alarms": n_all,
                "survivors": surv_all,
                "suppressed": supp_all,
                "suppression_pct": round(supp_all_pct, 2),
            },
        }
        print(f"  @ threshold {thr}: {suppressed}/{n_total} suppressed "
              f"({suppression_pct:.2f}%) [pipeline conf>={YOLO_CONF}]")
        print(f"    full set (conf>=0.25): {supp_all}/{n_all} ({supp_all_pct:.2f}%)")

    return {
        "total_crops": len(records),
        "pipeline_matched_crops": int(pipeline_mask.sum()),
        "note": f"Crops harvested at YOLO conf>=0.25; pipeline-matched filtered to conf>={YOLO_CONF}",
        "per_threshold": results_per_thresh,
        "per_crop": records,
    }


def main():
    t0 = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"YOLO conf threshold: {YOLO_CONF}")
    print(f"IoU match threshold: {IOU_MATCH_THRESH}")
    print(f"ValCNN thresholds: {THRESHOLDS}")
    print()

    # Load models
    print("Loading YOLO...")
    yolo = YOLO(str(YOLO_PT))
    print("Loading ValCNN...")
    valcnn = load_valcnn(device)
    print()

    # Run experiments
    drone_results = run_drone_retention(yolo, valcnn, device)
    bird_results = run_bird_suppression(valcnn, device)

    # Build tradeoff table
    print("\n" + "=" * 72)
    print("CASCADE ABLATION — TRADEOFF TABLE")
    print("=" * 72)
    print(f"{'Config':<26} | {'False alarms (bird set)':<26} | {'Real drones kept (DUT)':<24}")
    print("-" * 72)

    # Use pipeline-matched bird set for the primary table
    for thr in THRESHOLDS:
        bird_t = bird_results["per_threshold"][str(thr)]["pipeline_matched"]
        drone_t = drone_results["per_threshold"][str(thr)]

        n_fa_detector = bird_t["n_false_alarms"]
        n_fa_cascade = bird_t["survivors"]
        supp_pct = bird_t["suppression_pct"]
        retention = drone_t["retention_pct"]

        print(f"Detector alone (thr={thr})  | {n_fa_detector:>3} fires (baseline)       | 100.0% (baseline)")
        print(f"Full cascade   (thr={thr})  | {n_fa_cascade:>3} survivors ({supp_pct:.1f}% supp) | {retention:.1f}% retention")
        if thr != THRESHOLDS[-1]:
            print("-" * 72)

    print("=" * 72)

    # Verdicts
    print("\nVERDICTS:")
    for thr in THRESHOLDS:
        bird_t = bird_results["per_threshold"][str(thr)]["pipeline_matched"]
        drone_t = drone_results["per_threshold"][str(thr)]
        supp = bird_t["suppression_pct"]
        cost = drone_t["cost_pct"]
        print(f"  @ {thr}: The cascade suppresses {supp:.1f}% of false alarms "
              f"at a cost of {cost:.1f}% of real drones.")

    print(f"\nHONEST NOTES:")
    print(f"  - DUT detection mAP ~0.507 — retention measured only on drones YOLO")
    print(f"    actually detected (TP at IoU>={IOU_MATCH_THRESH}), isolating ValCNN's effect.")
    print(f"  - Bird set is cross-domain (kakitamedia, novel species) — suppression")
    print(f"    here is the realistic number, not inflated in-domain 100%.")
    print(f"  - Bird crops harvested at YOLO conf>=0.25; table uses conf>={YOLO_CONF}")
    print(f"    subset ({bird_results['pipeline_matched_crops']}/{bird_results['total_crops']}) "
          f"to match deployment pipeline threshold.")

    elapsed = time.time() - t0
    print(f"\nWall time: {elapsed:.1f}s")

    # Save JSON
    output = {
        "experiment": "cascade_ablation",
        "description": "Does ValCNN veto earn its place vs detector alone?",
        "configs": {
            "yolo_conf": YOLO_CONF,
            "yolo_imgsz": YOLO_IMGSZ,
            "iou_match_threshold": IOU_MATCH_THRESH,
            "valcnn_thresholds": THRESHOLDS,
            "pad_frac": PAD_FRAC,
        },
        "drone_set": {
            "dataset": "final_4087_deduped_yolo/test (DUT held-out)",
            "n_images": len(sorted(DUT_TEST_IMGS.glob("*.jpg"))),
            "total_gt_boxes": drone_results["total_gt_boxes"],
            "total_yolo_detections": drone_results["total_detections"],
            "total_true_positives": drone_results["total_true_positives"],
            "per_threshold": drone_results["per_threshold"],
        },
        "bird_set": {
            "dataset": "valcnn/crossdomain_neg_raw (kakitamedia bird YOLO FPs)",
            "total_crops": bird_results["total_crops"],
            "pipeline_matched_crops": bird_results["pipeline_matched_crops"],
            "harvest_conf": 0.25,
            "filter_conf": YOLO_CONF,
            "per_threshold": bird_results["per_threshold"],
        },
        "tradeoff": {},
        "honest_notes": [
            f"DUT detection mAP ~0.507; retention measured on TPs only (IoU>={IOU_MATCH_THRESH}), isolating ValCNN effect from YOLO misses.",
            "Bird set is cross-domain (kakitamedia novel species) — realistic suppression, not inflated in-domain 100%.",
            f"Bird crops harvested at conf>=0.25; primary results filtered to conf>={YOLO_CONF} to match pipeline.",
        ],
        "wall_seconds": round(elapsed, 1),
    }

    for thr in THRESHOLDS:
        bird_t = bird_results["per_threshold"][str(thr)]["pipeline_matched"]
        drone_t = drone_results["per_threshold"][str(thr)]
        output["tradeoff"][str(thr)] = {
            "false_alarm_suppression_pct": bird_t["suppression_pct"],
            "real_drone_retention_pct": drone_t["retention_pct"],
            "real_drone_cost_pct": drone_t["cost_pct"],
            "verdict": (
                f"The cascade suppresses {bird_t['suppression_pct']:.1f}% of false alarms "
                f"at a cost of {drone_t['cost_pct']:.1f}% of real drones."
            ),
        }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved: {OUT_JSON}")

    # Save CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "false_alarms_bird_set", "false_alarm_suppression_pct",
                    "real_drones_kept_pct", "real_drone_cost_pct", "threshold"])
        for thr in THRESHOLDS:
            bird_t = bird_results["per_threshold"][str(thr)]["pipeline_matched"]
            drone_t = drone_results["per_threshold"][str(thr)]
            w.writerow(["detector_alone",
                        bird_t["n_false_alarms"], "0.0",
                        "100.0", "0.0", thr])
            w.writerow(["full_cascade",
                        bird_t["survivors"],
                        f"{bird_t['suppression_pct']:.2f}",
                        f"{drone_t['retention_pct']:.2f}",
                        f"{drone_t['cost_pct']:.2f}",
                        thr])
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":
    main()
