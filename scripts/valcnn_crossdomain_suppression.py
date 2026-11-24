"""
Cross-domain bird-suppression test for ValCNN.

Harvest hard negatives from a NOVEL bird dataset (kakitamedia drone-shot birds,
never seen by detector or ValCNN). Test whether the in-domain 100%
bird-suppression of ValCNN holds cross-domain.

Note: val.json references subfolders not present on disk; the on-disk subfolders
(12/14/36/45/106) match train.json. Same MIT-licensed dataset, different split
label — using train.json as the ground-truth file for the images we have.

STEP 1 — Harvest YOLO false positives at conf=0.25, imgsz=960
STEP 2 — pHash leak check vs ValCNN train/{drone,bird}
STEP 3 — Score with ValCNN; report bird-suppression @ 0.5 and 0.837
STEP 4 — Verdict
"""
import os
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import imagehash
from torchvision import models, transforms
from ultralytics import YOLO

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
DS_ROOT = ROOT / "datasets" / "crossdomain_bird_test"
IMGS_ROOT = DS_ROOT / "images"
ANNOT_JSON = DS_ROOT / "annotations" / "train.json"  # see note above
VAL_JSON = DS_ROOT / "annotations" / "val.json"
YOLO_PT = ROOT / "models" / "yolo11s_combined_960_seed42_best.pt"
VALCNN_PT = ROOT / "models" / "valcnn_resnet18_best.pt"
A_DRONE = ROOT / "datasets" / "valcnn" / "train" / "drone"
A_BIRD = ROOT / "datasets" / "valcnn" / "train" / "bird"
NEG_OUT_DIR = ROOT / "datasets" / "valcnn" / "crossdomain_neg_raw"
OUT_JSON = ROOT / "outputs" / "valcnn_crossdomain_suppression.json"
OUT_CSV = ROOT / "outputs" / "valcnn_crossdomain_suppression.csv"

YOLO_CONF = 0.25
YOLO_IMGSZ = 960
PAD_FRAC = 0.10
BIRD_OVERLAP_IOU = 0.10
PHASH_HAMMING_THRESHOLD = 5
INPUT_SIZE = 128
BATCH = 32
THRESH_DEFAULT = 0.5
THRESH_OPERATING = 0.837

SAMPLE_LIMIT = 500
SEED = 42


def resolve_path(p_str: str) -> Path | None:
    parts = p_str.split("/")
    if len(parts) != 2:
        return None
    a, b = parts
    cand1 = IMGS_ROOT / a / b
    cand2 = IMGS_ROOT / a / a / b
    if cand1.exists():
        return cand1
    if cand2.exists():
        return cand2
    return None


def iou_xywh(a, b):
    """IoU between two boxes in (x, y, w, h) absolute pixel coords."""
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def make_valcnn():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def hash_dir(dirpath: Path):
    files = sorted(p for p in dirpath.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    hashes = []
    for p in files:
        try:
            h = imagehash.phash(Image.open(p).convert("RGB"))
        except Exception as e:
            print(f"[warn] phash failed for {p.name}: {e}")
            continue
        hashes.append(h)
    return hashes


def phash_uint64(h):
    bits = h.hash.flatten().astype(np.uint8)
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | np.uint64(int(b))
    return v


def min_hamming(h, A_uints):
    v = phash_uint64(h)
    xor = np.bitwise_xor(A_uints, v)
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    pc = np.unpackbits(bytes_view, axis=1).sum(axis=1)
    return int(pc.min())


def main():
    t_total = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    NEG_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------
    # Load annotations & build candidate image list
    # -----------------------------------------------------------
    print(f"[init] loading annotations: {ANNOT_JSON}")
    with open(ANNOT_JSON, "r") as f:
        annot = json.load(f)

    resolved = []
    for e in annot:
        rp = resolve_path(e["path"])
        if rp is None:
            continue
        # Need bird GT to do bird-overlap check; we accept entries even with
        # empty bbox (their FPs would be background FPs, tagged N).
        resolved.append({
            "path": rp,
            "bboxes": e.get("bbox", []),
            "labels": e.get("label", []),
        })

    has_bbox = sum(1 for r in resolved if r["bboxes"])
    print(f"[init] images resolvable on disk: {len(resolved)}  (with-bbox={has_bbox})")
    print(f"[init] using ONLY with-bbox entries to enable bird-overlap tagging")
    resolved = [r for r in resolved if r["bboxes"]]

    # Sample up to SAMPLE_LIMIT for runtime
    rng = random.Random(SEED)
    if len(resolved) > SAMPLE_LIMIT:
        resolved = rng.sample(resolved, SAMPLE_LIMIT)
    resolved.sort(key=lambda r: str(r["path"]))
    print(f"[init] sampled {len(resolved)} images (seed={SEED})")

    # -----------------------------------------------------------
    # STEP 1 — run YOLO, harvest FP crops
    # -----------------------------------------------------------
    print(f"\n[STEP1] loading YOLO: {YOLO_PT}")
    yolo = YOLO(str(YOLO_PT))

    fp_records = []      # one per FP detection
    n_dets = 0
    n_imgs_with_det = 0
    image_w_orig, image_h_orig = 3840, 2160  # safety default; will read from file
    t0 = time.time()
    for ii, rec in enumerate(resolved):
        ip = rec["path"]
        try:
            img = Image.open(ip).convert("RGB")
        except Exception as e:
            print(f"[warn] cannot open {ip}: {e}")
            continue
        W, H = img.size
        # Run YOLO at imgsz=960; ultralytics handles letterbox internally.
        # We pass the PIL image directly so the model sees the original; the
        # imgsz arg controls inference resolution. Resulting boxes are in
        # ORIGINAL image coordinates.
        results = yolo.predict(source=img, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        n_imgs_with_det += 1
        # GT bird boxes in original image coords
        gt_birds = []
        for bb, lab in zip(rec["bboxes"], rec["labels"]):
            x, y, w, h = bb
            gt_birds.append({"box": (x, y, w, h), "label": lab})
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes.cls is not None else None
        for di in range(len(xyxy)):
            x1, y1, x2, y2 = [float(v) for v in xyxy[di]]
            c = float(conf[di])
            bw = x2 - x1; bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            det_xywh = (x1, y1, bw, bh)
            # bird-overlap check
            best_iou = 0.0
            best_label = None
            for g in gt_birds:
                iou = iou_xywh(det_xywh, g["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_label = g["label"]
            bird_overlap = best_iou >= BIRD_OVERLAP_IOU
            # crop with 10% pad
            pad_x = PAD_FRAC * bw
            pad_y = PAD_FRAC * bh
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(W, int(round(x2 + pad_x)))
            cy2 = min(H, int(round(y2 + pad_y)))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = img.crop((cx1, cy1, cx2, cy2))
            sub = str(ip.relative_to(IMGS_ROOT)).replace("/", "_").replace("\\", "_")
            crop_fn = f"{sub.replace('.jpg', '')}__det{di}_conf{c:.2f}.jpg"
            crop_path = NEG_OUT_DIR / crop_fn
            crop.save(crop_path, "JPEG", quality=92)
            fp_records.append({
                "image": str(ip),
                "crop_file": crop_fn,
                "crop_path": str(crop_path),
                "det_idx": di,
                "conf": c,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "bird_overlap": bool(bird_overlap),
                "best_iou_to_bird": float(best_iou),
                "best_label": best_label,
            })
            n_dets += 1
        if (ii + 1) % 50 == 0:
            print(f"  [STEP1] {ii+1}/{len(resolved)} imgs   FPs so far={n_dets}   "
                  f"elapsed={time.time()-t0:.1f}s")

    print(f"\n[STEP1] images processed:      {len(resolved)}")
    print(f"[STEP1] images with any det:   {n_imgs_with_det}")
    print(f"[STEP1] total FP detections:   {n_dets}")
    n_bird_conf = sum(1 for r in fp_records if r["bird_overlap"])
    n_bg = n_dets - n_bird_conf
    print(f"[STEP1]   bird-confirmed FPs:  {n_bird_conf}   (IoU>={BIRD_OVERLAP_IOU} with GT bird)")
    print(f"[STEP1]   background FPs:      {n_bg}")
    label_counter = Counter(r["best_label"] for r in fp_records if r["bird_overlap"])
    print(f"[STEP1]   bird-FP label dist:  {dict(label_counter)}")
    print(f"[STEP1] elapsed: {time.time()-t0:.1f}s")

    # -----------------------------------------------------------
    # STEP 2 — leak check vs ValCNN train/{drone,bird}
    # -----------------------------------------------------------
    print(f"\n[STEP2] pHashing ValCNN training crops...")
    A_drone_h = hash_dir(A_DRONE)
    A_bird_h = hash_dir(A_BIRD)
    print(f"[STEP2] A_drone hashes: {len(A_drone_h)}   A_bird hashes: {len(A_bird_h)}")

    A_all_uints = np.array(
        [phash_uint64(h) for h in A_drone_h + A_bird_h],
        dtype=np.uint64,
    )

    print(f"[STEP2] hashing {len(fp_records)} FP crops & checking leakage...")
    leak_count = 0
    leak_drone = 0
    leak_bird = 0
    drone_split = len(A_drone_h)
    for r in fp_records:
        try:
            h = imagehash.phash(Image.open(r["crop_path"]).convert("RGB"))
        except Exception:
            r["min_hamming_to_A"] = -1
            r["is_leak"] = False
            continue
        v = phash_uint64(h)
        xor = np.bitwise_xor(A_all_uints, v)
        bytes_view = xor.view(np.uint8).reshape(-1, 8)
        pc = np.unpackbits(bytes_view, axis=1).sum(axis=1)
        mh = int(pc.min())
        r["min_hamming_to_A"] = mh
        is_leak = mh <= PHASH_HAMMING_THRESHOLD
        r["is_leak"] = is_leak
        if is_leak:
            leak_count += 1
            ix = int(pc.argmin())
            if ix < drone_split:
                leak_drone += 1
            else:
                leak_bird += 1
    print(f"[STEP2] total leaks (hamming<={PHASH_HAMMING_THRESHOLD}): {leak_count}")
    print(f"[STEP2]   to A_drone: {leak_drone}")
    print(f"[STEP2]   to A_bird : {leak_bird}")

    clean_records = [r for r in fp_records if not r["is_leak"]]
    print(f"[STEP2] clean FP crops for ValCNN scoring: {len(clean_records)}")

    # -----------------------------------------------------------
    # STEP 3 — score with ValCNN
    # -----------------------------------------------------------
    print(f"\n[STEP3] loading ValCNN: {VALCNN_PT}")
    ck = torch.load(VALCNN_PT, map_location="cpu", weights_only=False)
    model = make_valcnn()
    if isinstance(ck, dict) and "model_state" in ck:
        model.load_state_dict(ck["model_state"])
    elif isinstance(ck, dict) and "state_dict" in ck:
        model.load_state_dict(ck["state_dict"])
    else:
        model.load_state_dict(ck)
    model.eval()
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        norm,
    ])

    scores = np.zeros(len(clean_records), dtype=np.float32)
    batch_t = []; batch_pos = []
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(clean_records):
            try:
                img = Image.open(r["crop_path"]).convert("RGB")
            except Exception as e:
                scores[k] = -1
                continue
            x = eval_tf(img)
            batch_t.append(x); batch_pos.append(k)
            if len(batch_t) == BATCH:
                bt = torch.stack(batch_t)
                logit = model(bt).squeeze(1)
                sc = torch.sigmoid(logit).numpy()
                for pos, s in zip(batch_pos, sc):
                    scores[pos] = s
                batch_t, batch_pos = [], []
        if batch_t:
            bt = torch.stack(batch_t)
            logit = model(bt).squeeze(1)
            sc = torch.sigmoid(logit).numpy()
            for pos, s in zip(batch_pos, sc):
                scores[pos] = s
    print(f"[STEP3] scored {len(clean_records)} crops in {time.time()-t0:.1f}s")

    for k, r in enumerate(clean_records):
        r["valcnn_score"] = float(scores[k])
        r["suppressed_at_0_5"] = bool(scores[k] < 0.5)
        r["suppressed_at_operating"] = bool(scores[k] < THRESH_OPERATING)

    def suppression(thr, mask=None):
        s = scores if mask is None else scores[mask]
        if len(s) == 0:
            return 0.0, 0, 0
        suppressed = int((s < thr).sum())
        return suppressed / len(s), suppressed, len(s)

    overall_05, supp05, n_total = suppression(0.5)
    overall_op, suppop, _ = suppression(THRESH_OPERATING)

    # Per-label suppression for bird-confirmed FPs
    bird_labels = np.array([
        (r["best_label"] if r["bird_overlap"] else None) for r in clean_records
    ], dtype=object)
    bird_mask = np.array([r["bird_overlap"] for r in clean_records])
    bg_mask = ~bird_mask

    bird_05_ret, bird_05_n, bird_05_total = suppression(0.5, bird_mask)
    bird_op_ret, bird_op_n, _ = suppression(THRESH_OPERATING, bird_mask)
    bg_05_ret, bg_05_n, bg_05_total = suppression(0.5, bg_mask)
    bg_op_ret, bg_op_n, _ = suppression(THRESH_OPERATING, bg_mask)

    def per_label(thr):
        out = {}
        for lab in set(l for l in bird_labels if l is not None):
            mask = (bird_labels == lab)
            ret, n_supp, n = suppression(thr, mask)
            out[lab] = {"suppression": ret, "suppressed": n_supp, "n": int(n)}
        return out
    per_label_05 = per_label(0.5)
    per_label_op = per_label(THRESH_OPERATING)

    bin_edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.837, 0.9, 1.000001]
    hist, _ = np.histogram(scores, bins=bin_edges)
    hist_payload = [
        {"lo": float(bin_edges[i]), "hi": float(bin_edges[i+1]), "n": int(hist[i])}
        for i in range(len(hist))
    ]
    score_stats = {
        "mean": float(scores.mean()) if len(scores) else 0.0,
        "median": float(np.median(scores)) if len(scores) else 0.0,
        "p05": float(np.percentile(scores, 5)) if len(scores) else 0.0,
        "p25": float(np.percentile(scores, 25)) if len(scores) else 0.0,
        "p75": float(np.percentile(scores, 75)) if len(scores) else 0.0,
        "p95": float(np.percentile(scores, 95)) if len(scores) else 0.0,
        "min": float(scores.min()) if len(scores) else 0.0,
        "max": float(scores.max()) if len(scores) else 0.0,
    }

    print("\n========== STEP 3: CROSS-DOMAIN BIRD-SUPPRESSION ==========")
    print(f"clean cross-domain FP crops scored: {n_total}")
    print(f"\nthreshold = 0.5:")
    print(f"  overall bird-suppression: {overall_05*100:.2f}%   ({supp05}/{n_total})")
    print(f"    bird-confirmed FPs:     {bird_05_ret*100:.2f}%   ({bird_05_n}/{bird_05_total})")
    print(f"    background FPs:         {bg_05_ret*100:.2f}%   ({bg_05_n}/{bg_05_total})")
    for lab, d in per_label_05.items():
        print(f"      {lab:11s} {d['suppression']*100:6.2f}%   ({d['suppressed']}/{d['n']})")
    print(f"\nthreshold = {THRESH_OPERATING} (deployment):")
    print(f"  overall bird-suppression: {overall_op*100:.2f}%   ({suppop}/{n_total})")
    print(f"    bird-confirmed FPs:     {bird_op_ret*100:.2f}%   ({bird_op_n}/{bird_05_total})")
    print(f"    background FPs:         {bg_op_ret*100:.2f}%   ({bg_op_n}/{bg_05_total})")
    for lab, d in per_label_op.items():
        print(f"      {lab:11s} {d['suppression']*100:6.2f}%   ({d['suppressed']}/{d['n']})")
    print("\nconfidence distribution of ValCNN drone-scores (lower = more 'bird'):")
    for b in hist_payload:
        print(f"  [{b['lo']:.3f}, {b['hi']:.3f})   n={b['n']}")
    print(f"\nscore stats: mean={score_stats['mean']:.3f}  median={score_stats['median']:.3f}  "
          f"p05={score_stats['p05']:.3f}  p95={score_stats['p95']:.3f}")
    print("===========================================================")

    # -----------------------------------------------------------
    # STEP 4 — verdict
    # -----------------------------------------------------------
    baseline = 1.00
    if overall_op >= 0.90:
        verdict_label = "GENERALISES"
        verdict_msg = (
            "Cross-domain bird-suppression >= 90% at the deployment operating "
            "point. ValCNN's bird-rejection generalises to novel drone-shot "
            "birds. Verifier is robust to bird domain-shift."
        )
    elif overall_op >= 0.70:
        verdict_label = "MIXED"
        verdict_msg = (
            "Cross-domain bird-suppression in the 70-90% band. ValCNN partially "
            "generalises but degrades materially on novel birds. Multi-source "
            "negatives would improve robustness."
        )
    else:
        verdict_label = "OVER-FIT"
        verdict_msg = (
            "Cross-domain bird-suppression < 70%. ValCNN is over-fit to its "
            "in-domain (dvb) bird distribution; novel bird species pass through "
            "the verifier as drones. Honest limitation; multi-source negatives "
            "required."
        )

    print("\n========== STEP 4: VERDICT ==========")
    print(f"in-domain baseline (dvb birds): {baseline*100:.2f}% bird-suppression @ {THRESH_OPERATING}")
    print(f"cross-domain @ 0.5  : {overall_05*100:.2f}%  (delta={(overall_05-baseline)*100:+.2f}pp)")
    print(f"cross-domain @ {THRESH_OPERATING}: {overall_op*100:.2f}%  (delta={(overall_op-baseline)*100:+.2f}pp vs baseline)")
    print(f"VERDICT: {verdict_label}")
    print(verdict_msg)
    print("=====================================")

    # -----------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------
    out = {
        "dataset": "kakitamedia drone-shot birds (MIT-licensed)",
        "annotation_file_used": str(ANNOT_JSON),
        "note": (
            "val.json references subfolders not present on disk; on-disk "
            "subfolders (12/14/36/45/106) match train.json. Same dataset, "
            "different split label — train.json is the only resolvable file "
            "for the images we have."
        ),
        "yolo_pt": str(YOLO_PT),
        "valcnn_pt": str(VALCNN_PT),
        "yolo_conf": YOLO_CONF,
        "yolo_imgsz": YOLO_IMGSZ,
        "pad_frac": PAD_FRAC,
        "bird_overlap_iou": BIRD_OVERLAP_IOU,
        "phash_hamming_threshold": PHASH_HAMMING_THRESHOLD,
        "input_size": INPUT_SIZE,
        "sample_limit": SAMPLE_LIMIT,
        "seed": SEED,
        "n_images_sampled": len(resolved),
        "step1_fp_harvest": {
            "n_images_with_any_det": n_imgs_with_det,
            "n_fp_detections": n_dets,
            "bird_confirmed_fps": n_bird_conf,
            "background_fps": n_bg,
            "bird_fp_label_dist": dict(label_counter),
        },
        "step2_leak_check": {
            "phash_threshold": PHASH_HAMMING_THRESHOLD,
            "total_leaks": leak_count,
            "leaks_to_A_drone": leak_drone,
            "leaks_to_A_bird": leak_bird,
            "clean_crops": len(clean_records),
        },
        "step3_suppression": {
            "n_total": int(n_total),
            "at_0_5": {
                "overall_suppression": float(overall_05),
                "suppressed": int(supp05),
                "n": int(n_total),
                "bird_confirmed": {"suppression": float(bird_05_ret), "suppressed": int(bird_05_n), "n": int(bird_05_total)},
                "background":     {"suppression": float(bg_05_ret),   "suppressed": int(bg_05_n),   "n": int(bg_05_total)},
                "per_bird_label": per_label_05,
            },
            "at_operating": {
                "threshold": THRESH_OPERATING,
                "overall_suppression": float(overall_op),
                "suppressed": int(suppop),
                "n": int(n_total),
                "bird_confirmed": {"suppression": float(bird_op_ret), "suppressed": int(bird_op_n), "n": int(bird_05_total)},
                "background":     {"suppression": float(bg_op_ret),   "suppressed": int(bg_op_n),   "n": int(bg_05_total)},
                "per_bird_label": per_label_op,
            },
            "score_histogram": hist_payload,
            "score_stats": score_stats,
        },
        "step4_verdict": {
            "in_domain_baseline_at_operating": baseline,
            "crossdomain_suppression_at_0_5": float(overall_05),
            "crossdomain_suppression_at_operating": float(overall_op),
            "delta_pp_vs_baseline_at_operating": float((overall_op - baseline) * 100),
            "label": verdict_label,
            "message": verdict_msg,
        },
        "wall_seconds": time.time() - t_total,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] {OUT_JSON}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image", "crop_file", "det_idx", "conf",
            "x1", "y1", "x2", "y2",
            "bird_overlap", "best_iou_to_bird", "best_label",
            "min_hamming_to_A", "is_leak",
            "valcnn_score", "suppressed_at_0_5", "suppressed_at_operating",
        ])
        for r in fp_records:
            w.writerow([
                r["image"], r["crop_file"], r["det_idx"], f"{r['conf']:.4f}",
                f"{r['x1']:.2f}", f"{r['y1']:.2f}", f"{r['x2']:.2f}", f"{r['y2']:.2f}",
                int(r["bird_overlap"]), f"{r['best_iou_to_bird']:.4f}", r["best_label"] or "",
                r.get("min_hamming_to_A", ""),
                int(r.get("is_leak", False)),
                r.get("valcnn_score", ""),
                int(r.get("suppressed_at_0_5", 0)) if "valcnn_score" in r else "",
                int(r.get("suppressed_at_operating", 0)) if "valcnn_score" in r else "",
            ])
    print(f"[save] {OUT_CSV}")
    print(f"\n[done] total wall time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
