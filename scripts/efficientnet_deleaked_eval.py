"""
De-leak the EfficientNetB0 type-classifier test evaluation.

Drops every test crop with a hamming<=5 near-duplicate in train, then re-runs
inference on (a) the original 592-image test set and (b) the de-leaked set.
Reports overall accuracy, balanced accuracy, per-class P/R/F1, confusion
matrix, and Wilson 95% CI on overall accuracy.

Inference-only. No retraining. No files modified on disk.

Output: outputs/efficientnetb0_deleaked_eval.json
        outputs/efficientnetb0_deleaked_leaks.csv  (per-test-crop leak record)
"""
import os
import csv
import io
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import imagehash
from torchvision import transforms
from torchvision.models import efficientnet_b0

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
DS = ROOT / "_archive_pre_session10" / "datasets" / "drone_type_crops"
MODEL_PT = ROOT / "models" / "efficientnetb0_drone_best.pth"
OUT_JSON = ROOT / "outputs" / "efficientnetb0_deleaked_eval.json"
OUT_CSV = ROOT / "outputs" / "efficientnetb0_deleaked_leaks.csv"

CLASS_NAMES = ["fixed_wing", "rotary_wing", "unknown"]
N_CLASSES = len(CLASS_NAMES)
INPUT_SIZE = 224
BATCH = 32
PHASH_HAMMING_THRESHOLD = 5
DISSERTATION_HEADLINE = 0.9950  # 99.50% on n=598


def phash_uint64(h):
    bits = h.hash.flatten().astype(np.uint8)
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | np.uint64(int(b))
    return v


def hash_split(split: str):
    """Hash every fixed_wing/rotary_wing image in a split.
    Returns list of dicts with class, path, hash."""
    out = []
    for c in ("fixed_wing", "rotary_wing"):
        d = DS / split / c
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                h = imagehash.phash(Image.open(p).convert("RGB"))
            except Exception as e:
                continue
            out.append({"split": split, "class": c, "path": p, "hash": h})
    return out


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z*z / n
    centre = (phat + z*z / (2*n)) / denom
    half = (z * math.sqrt(phat*(1-phat)/n + z*z/(4*n*n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def make_model():
    m = efficientnet_b0(weights=None)
    in_feat = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_feat, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, N_CLASSES),
    )
    return m


def evaluate(model, records, eval_tf, label_name: str):
    """records: list of dicts with class & path. Returns dict of metrics."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    y_true = np.array([CLASS_NAMES.index(r["class"]) for r in records], dtype=np.int64)
    y_pred = np.zeros(n, dtype=np.int64)
    scores = np.zeros((n, N_CLASSES), dtype=np.float32)

    batch_imgs = []
    batch_idx = []
    t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(records):
            try:
                im = Image.open(r["path"]).convert("RGB")
            except Exception:
                y_pred[i] = -1
                continue
            x = eval_tf(im)
            batch_imgs.append(x)
            batch_idx.append(i)
            if len(batch_imgs) == BATCH:
                bt = torch.stack(batch_imgs)
                logit = model(bt)
                prob = torch.softmax(logit, dim=1).cpu().numpy()
                pred = prob.argmax(axis=1)
                for k, idx in enumerate(batch_idx):
                    y_pred[idx] = int(pred[k])
                    scores[idx] = prob[k]
                batch_imgs, batch_idx = [], []
        if batch_imgs:
            bt = torch.stack(batch_imgs)
            logit = model(bt)
            prob = torch.softmax(logit, dim=1).cpu().numpy()
            pred = prob.argmax(axis=1)
            for k, idx in enumerate(batch_idx):
                y_pred[idx] = int(pred[k])
                scores[idx] = prob[k]
    elapsed = time.time() - t0

    # Metrics
    correct = (y_pred == y_true).sum()
    overall_acc = float(correct) / n

    # Confusion matrix (3x3 — even though unknown has 0 GT, it may receive predictions)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if p < 0:
            continue
        cm[t, p] += 1

    per_class = {}
    recalls = []
    for ci, cname in enumerate(CLASS_NAMES):
        tp = int(cm[ci, ci])
        fn = int(cm[ci, :].sum() - tp)
        fp = int(cm[:, ci].sum() - tp)
        support = int(cm[ci, :].sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[cname] = {
            "support": support,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
        }
        if support > 0:
            recalls.append(recall)
    balanced_acc = float(np.mean(recalls)) if recalls else 0.0

    ci_lo, ci_hi = wilson_ci(int(correct), n)

    return {
        "label": label_name,
        "n": n,
        "n_fixed_wing": int((y_true == 0).sum()),
        "n_rotary_wing": int((y_true == 1).sum()),
        "n_unknown_gt": int((y_true == 2).sum()),
        "correct": int(correct),
        "overall_accuracy": overall_acc,
        "wilson_95ci_lo": ci_lo,
        "wilson_95ci_hi": ci_hi,
        "balanced_accuracy": balanced_acc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_rows": CLASS_NAMES,
        "confusion_matrix_cols": CLASS_NAMES,
        "predicted_unknown_count": int((y_pred == 2).sum()),
        "inference_seconds": elapsed,
    }


def main():
    t_total = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    print(f"[init] dataset: {DS}")
    print(f"[init] model:   {MODEL_PT}")

    # ---------- STEP 1: IDENTIFY LEAKS ----------
    print("\n========== STEP 1: IDENTIFY LEAKS ==========")
    print("hashing train...")
    train = hash_split("train")
    print(f"  train: {len(train)} crops")
    print("hashing test...")
    test = hash_split("test")
    print(f"  test:  {len(test)} crops")

    train_uints = np.array([phash_uint64(r["hash"]) for r in train], dtype=np.uint64)

    leaks = []  # one per test crop that has any train near-dup
    test_leak_flags = []
    for ti, tr in enumerate(test):
        v = phash_uint64(tr["hash"])
        xor = np.bitwise_xor(train_uints, v)
        bv = xor.view(np.uint8).reshape(-1, 8)
        pc = np.unpackbits(bv, axis=1).sum(axis=1)
        mh = int(pc.min())
        if mh <= PHASH_HAMMING_THRESHOLD:
            argmin = int(pc.argmin())
            tr_match = train[argmin]
            leaks.append({
                "test_class": tr["class"],
                "test_path": tr["path"].name,
                "train_class": tr_match["class"],
                "train_path": tr_match["path"].name,
                "hamming": mh,
                "class_mismatch": tr["class"] != tr_match["class"],
            })
            test_leak_flags.append(True)
        else:
            test_leak_flags.append(False)

    n_leaks = len(leaks)
    class_mismatch_count = sum(1 for l in leaks if l["class_mismatch"])
    print(f"\nleaked test crops (hamming<={PHASH_HAMMING_THRESHOLD}): {n_leaks}/{len(test)} "
          f"({n_leaks/len(test)*100:.1f}%)")
    print(f"  class-mismatch leaks (label disagreement): {class_mismatch_count}")
    print(f"\nclass mismatches (manual eyeball candidates — NOT auto-fixed):")
    for l in leaks:
        if l["class_mismatch"]:
            print(f"  [h={l['hamming']}] test/{l['test_class']}/{l['test_path']}")
            print(f"        <-> train/{l['train_class']}/{l['train_path']}")
    print(f"\nfirst 15 leak rows:")
    for l in leaks[:15]:
        print(f"  [h={l['hamming']}] test/{l['test_class']:<11}/{l['test_path']}")
        print(f"          train/{l['train_class']:<11}/{l['train_path']}")

    # ---------- STEP 2: BUILD CLEAN TEST SET ----------
    print("\n========== STEP 2: DE-LEAKED TEST SET ==========")
    clean_test = [r for r, flag in zip(test, test_leak_flags) if not flag]
    orig_fw = sum(1 for r in test if r["class"] == "fixed_wing")
    orig_rw = sum(1 for r in test if r["class"] == "rotary_wing")
    clean_fw = sum(1 for r in clean_test if r["class"] == "fixed_wing")
    clean_rw = sum(1 for r in clean_test if r["class"] == "rotary_wing")
    print(f"original test:  n={len(test)}   FW={orig_fw}  RW={orig_rw}  "
          f"(skew RW:FW = {orig_rw/max(orig_fw,1):.2f}x)")
    print(f"de-leaked test: n={len(clean_test)}   FW={clean_fw}  RW={clean_rw}  "
          f"(skew RW:FW = {clean_rw/max(clean_fw,1):.2f}x)")
    print(f"removed: {len(test)-len(clean_test)} crops "
          f"(FW dropped={orig_fw-clean_fw}, RW dropped={orig_rw-clean_rw})")

    # ---------- Load model ----------
    print(f"\n[load] {MODEL_PT}")
    model = make_model()
    sd = torch.load(MODEL_PT, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if isinstance(sd, dict) and "model_state" in sd:
        sd = sd["model_state"]
    model.load_state_dict(sd)
    model.eval()

    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        norm,
    ])

    # ---------- STEP 3: RE-EVALUATE ----------
    print("\n========== STEP 3: RE-EVALUATE (original 592 vs de-leaked) ==========")

    res_orig = evaluate(model, test, eval_tf, "original_592")
    res_clean = evaluate(model, clean_test, eval_tf, "deleaked")

    # Pretty-print side by side
    def print_block(res):
        print(f"\n[{res['label']}]  n={res['n']}  "
              f"(FW={res['n_fixed_wing']}, RW={res['n_rotary_wing']}, "
              f"unknown_gt={res['n_unknown_gt']})")
        print(f"  overall accuracy : {res['overall_accuracy']*100:.2f}%   "
              f"(Wilson 95% CI: [{res['wilson_95ci_lo']*100:.2f}%, "
              f"{res['wilson_95ci_hi']*100:.2f}%])")
        print(f"  balanced accuracy: {res['balanced_accuracy']*100:.2f}%")
        print(f"  predictions of 'unknown' class: {res['predicted_unknown_count']}")
        print(f"  per-class metrics:")
        for cname in CLASS_NAMES:
            pc = res["per_class"][cname]
            if pc["support"] == 0:
                continue
            print(f"    {cname:<12} support={pc['support']:>3}  "
                  f"P={pc['precision']*100:6.2f}%  R={pc['recall']*100:6.2f}%  "
                  f"F1={pc['f1']*100:6.2f}%  (TP={pc['tp']} FP={pc['fp']} FN={pc['fn']})")
        print(f"  confusion matrix (rows=GT, cols=PRED, classes={CLASS_NAMES}):")
        for ci, cname in enumerate(CLASS_NAMES):
            row = res["confusion_matrix"][ci]
            print(f"    {cname:<12} {row}")

    print_block(res_orig)
    print_block(res_clean)

    # ---------- STEP 4: REPORT ----------
    delta_raw = (res_clean["overall_accuracy"] - res_orig["overall_accuracy"]) * 100
    delta_vs_diss = (res_clean["overall_accuracy"] - DISSERTATION_HEADLINE) * 100
    delta_orig_vs_diss = (res_orig["overall_accuracy"] - DISSERTATION_HEADLINE) * 100

    print("\n========== STEP 4: HEADLINE COMPARISON ==========")
    print(f"  Dissertation (n=598, pre-Session-5 dedup): 99.50% raw")
    print(f"  Original 592 (post-Session-5):             "
          f"{res_orig['overall_accuracy']*100:.2f}% raw   "
          f"({res_orig['balanced_accuracy']*100:.2f}% balanced)   "
          f"delta vs dissertation = {delta_orig_vs_diss:+.2f} pp")
    print(f"  De-leaked test (n={res_clean['n']}, leak-stripped):  "
          f"{res_clean['overall_accuracy']*100:.2f}% raw   "
          f"({res_clean['balanced_accuracy']*100:.2f}% balanced)   "
          f"delta vs dissertation = {delta_vs_diss:+.2f} pp")
    print(f"  De-leaking impact on raw acc:              {delta_raw:+.2f} pp "
          f"(n={res_orig['n']-res_clean['n']} leaked test crops removed)")
    print()
    print(f"  Majority-class baseline (always predict RW) on de-leaked: "
          f"{res_clean['n_rotary_wing']/max(res_clean['n'],1)*100:.2f}%")
    print()
    print("  Note: this is still IN-DOMAIN evaluation on a single Roboflow source")
    print("  (drone-detect-suvzw). Cross-domain test on a novel platform set is")
    print("  the next experiment; the de-leaked number is the in-domain ceiling.")

    # ---------- Save outputs ----------
    out = {
        "dataset_root": str(DS),
        "model_pt": str(MODEL_PT),
        "phash_hamming_threshold": PHASH_HAMMING_THRESHOLD,
        "input_size": INPUT_SIZE,
        "class_names": CLASS_NAMES,
        "dissertation_headline_n": 598,
        "dissertation_headline_acc": DISSERTATION_HEADLINE,
        "step1_leaks": {
            "test_total": len(test),
            "leaked_test_crops": n_leaks,
            "leaked_pct": n_leaks / max(len(test), 1),
            "class_mismatch_leaks": class_mismatch_count,
        },
        "step2_test_sets": {
            "original_592": {
                "n": len(test),
                "fixed_wing": orig_fw,
                "rotary_wing": orig_rw,
            },
            "deleaked": {
                "n": len(clean_test),
                "fixed_wing": clean_fw,
                "rotary_wing": clean_rw,
                "removed_fw": orig_fw - clean_fw,
                "removed_rw": orig_rw - clean_rw,
            },
        },
        "step3_eval": {
            "original_592": res_orig,
            "deleaked": res_clean,
        },
        "step4_summary": {
            "dissertation_acc": DISSERTATION_HEADLINE,
            "original_592_raw_acc": res_orig["overall_accuracy"],
            "original_592_balanced_acc": res_orig["balanced_accuracy"],
            "deleaked_raw_acc": res_clean["overall_accuracy"],
            "deleaked_balanced_acc": res_clean["balanced_accuracy"],
            "deleak_impact_pp": delta_raw,
            "deleaked_minus_dissertation_pp": delta_vs_diss,
            "majority_baseline_on_deleaked": (
                res_clean["n_rotary_wing"] / max(res_clean["n"], 1)
            ),
            "remaining_caveats": [
                "Still single-source (Roboflow drone-detect-suvzw)",
                "3.3-3.4x RW:FW class skew; report balanced accuracy alongside raw",
                "Unknown class has zero GT in test (3-output head with class 2 inactive)",
                "Cross-domain (non-Roboflow) test is the next experiment",
            ],
        },
        "wall_seconds": time.time() - t_total,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n[save] {OUT_JSON}")

    # Leaks CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "test_class", "test_filename",
            "train_class", "train_filename",
            "hamming", "class_mismatch",
        ])
        for l in leaks:
            w.writerow([
                l["test_class"], l["test_path"],
                l["train_class"], l["train_path"],
                l["hamming"], int(l["class_mismatch"]),
            ])
    print(f"[save] {OUT_CSV}")
    print(f"\n[done] total wall time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
