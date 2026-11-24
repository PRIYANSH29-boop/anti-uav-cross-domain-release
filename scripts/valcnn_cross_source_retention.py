"""
Cross-source drone-retention test for ValCNN, using a MEASURED-OVERLAP
definition of "novel" (not source-name filtering).

A = ValCNN's training drone crops:  datasets/valcnn/train/drone/
B = drone GT crops from the combined pool:
    datasets/combined_orig_plus_merged_yolo/  (class-0 boxes, 10% pad,
    matching how ValCNN positives were cropped)

STEP 1 pHash both, flag every B near-dup of A (hamming <= 5).
STEP 2 Novel test set = B with min hamming > 5 to ALL of A.
STEP 3 Run models/valcnn_resnet18_best.pt at thresholds 0.5 and 0.837.
STEP 4 Verdict.

Outputs:
  outputs/valcnn_cross_source_retention.json
  outputs/valcnn_cross_source_retention.csv
"""
import os
import csv
import io
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import imagehash
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
A_DIR = ROOT / "datasets" / "valcnn" / "train" / "drone"
COMB = ROOT / "datasets" / "combined_orig_plus_merged_yolo"
MODEL_PT = ROOT / "models" / "valcnn_resnet18_best.pt"
OUT_JSON = ROOT / "outputs" / "valcnn_cross_source_retention.json"
OUT_CSV = ROOT / "outputs" / "valcnn_cross_source_retention.csv"

PAD_FRAC = 0.10
PHASH_HAMMING_THRESHOLD = 5
INPUT_SIZE = 128
BATCH = 32
THRESH_DEFAULT = 0.5
THRESH_OPERATING = 0.837


def src_from_filename(fn: str) -> str:
    stem = Path(fn).stem
    if stem.startswith("orig__"):
        return "orig"
    head = stem.split("__", 1)[0]
    if head in ("det_fly", "tib_net", "halmstad_v"):
        return head
    return "unknown"


def crop_class0(img_path: Path, lbl_path: Path):
    """Yield (idx, PIL crop with 10% pad) for each class-0 box in label file."""
    if not lbl_path.exists():
        return
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception:
        return
    W, H = img.size
    with open(lbl_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    idx = 0
    for ln in lines:
        parts = ln.split()
        if parts[0] != "0":
            continue
        _, cx, cy, w, h = parts[:5]
        cx, cy, w, h = float(cx), float(cy), float(w), float(h)
        bw, bh = w * W, h * H
        bx1 = cx * W - bw / 2
        by1 = cy * H - bh / 2
        bx2 = cx * W + bw / 2
        by2 = cy * H + bh / 2
        pad_x = PAD_FRAC * bw
        pad_y = PAD_FRAC * bh
        x1 = max(0, int(round(bx1 - pad_x)))
        y1 = max(0, int(round(by1 - pad_y)))
        x2 = min(W, int(round(bx2 + pad_x)))
        y2 = min(H, int(round(by2 + pad_y)))
        if x2 <= x1 or y2 <= y1:
            continue
        yield idx, img.crop((x1, y1, x2, y2))
        idx += 1


def hash_dir(dirpath: Path):
    """pHash every .jpg under dirpath. Returns (filenames list, hashes list)."""
    files = sorted(p for p in dirpath.iterdir() if p.suffix.lower() == ".jpg")
    hashes = []
    valid = []
    for p in files:
        try:
            h = imagehash.phash(Image.open(p).convert("RGB"))
        except Exception as e:
            print(f"[warn] phash failed for {p.name}: {e}")
            continue
        hashes.append(h)
        valid.append(p.name)
    return valid, hashes


def make_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def main():
    t_total = time.time()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------
    # Build B in memory: crop every class-0 box from the combined pool
    # across train/val/test, tag with source provenance.
    # -----------------------------------------------------------
    print(f"[B] cropping drone GT boxes from {COMB} ...")
    B_records = []  # dicts: {b_id, split, src_image, box_idx, source, pil}
    n_label_files = 0
    for split in ("train", "val", "test"):
        img_dir = COMB / split / "images"
        lbl_dir = COMB / split / "labels"
        for lp in sorted(lbl_dir.glob("*.txt")):
            n_label_files += 1
            ip = img_dir / (lp.stem + ".jpg")
            if not ip.exists():
                continue
            for box_idx, crop in crop_class0(ip, lp):
                B_records.append({
                    "split": split,
                    "src_image": ip.name,
                    "box_idx": box_idx,
                    "source": src_from_filename(ip.name),
                    "pil": crop,
                })
        print(f"  {split}: cumulative B crops = {len(B_records)}")

    print(f"[B] total label files scanned: {n_label_files}")
    print(f"[B] total drone crops:         {len(B_records)}")

    # -----------------------------------------------------------
    # pHash A and B
    # -----------------------------------------------------------
    print(f"\n[A] pHashing {A_DIR} ...")
    A_files, A_hashes = hash_dir(A_DIR)
    print(f"[A] {len(A_files)} crops hashed")

    print(f"\n[B] pHashing in-memory crops ...")
    B_hashes = []
    bad = 0
    for rec in B_records:
        try:
            B_hashes.append(imagehash.phash(rec["pil"]))
        except Exception:
            B_hashes.append(None)
            bad += 1
    print(f"[B] hashed {sum(h is not None for h in B_hashes)}/{len(B_records)} (failed={bad})")

    # -----------------------------------------------------------
    # STEP 1 — leak check (every B vs every A at hamming <= 5)
    # -----------------------------------------------------------
    print(f"\n[STEP1] hamming(<= {PHASH_HAMMING_THRESHOLD}) leak check  A x B ...")
    t0 = time.time()
    # Convert A_hashes to numpy bit-array (64 bits) for fast vector ops
    def hash_to_uint64(h):
        # imagehash.ImageHash stores .hash as bool ndarray; flatten to a 64-bit int
        bits = h.hash.flatten().astype(np.uint8)
        v = np.uint64(0)
        for b in bits:
            v = (v << np.uint64(1)) | np.uint64(int(b))
        return v

    A_uints = np.array([hash_to_uint64(h) for h in A_hashes], dtype=np.uint64)

    def min_hamming_to_A(h):
        if h is None:
            return -1
        v = hash_to_uint64(h)
        xor = np.bitwise_xor(A_uints, v)
        # popcount via numpy
        # decompose into bytes and use unpackbits
        bytes_view = xor.view(np.uint8).reshape(-1, 8)
        bits = np.unpackbits(bytes_view, axis=1)
        pc = bits.sum(axis=1)
        return int(pc.min())

    near_dup_flags = []
    min_hams = []
    for h in B_hashes:
        mh = min_hamming_to_A(h)
        min_hams.append(mh)
        near_dup_flags.append(mh != -1 and mh <= PHASH_HAMMING_THRESHOLD)

    n_B = len(B_records)
    n_near = sum(near_dup_flags)
    n_novel = sum((not f) and (mh != -1) for f, mh in zip(near_dup_flags, min_hams))
    n_failed = sum(mh == -1 for mh in min_hams)
    print(f"[STEP1] B total:        {n_B}")
    print(f"[STEP1] near-dup to A:  {n_near}   (excluded)")
    print(f"[STEP1] CLEAN/novel:    {n_novel}  (valid test set)")
    print(f"[STEP1] hash failures:  {n_failed}")
    print(f"[STEP1] elapsed:        {time.time()-t0:.1f}s")

    step1_payload = {
        "B_total": n_B,
        "near_dup_to_A_hamming_le_5": n_near,
        "clean_novel": n_novel,
        "hash_failed": n_failed,
        "phash_threshold": PHASH_HAMMING_THRESHOLD,
        "A_total": len(A_files),
    }

    # -----------------------------------------------------------
    # STEP 2 — novel set with provenance breakdown
    # -----------------------------------------------------------
    novel_indices = [i for i, (f, mh) in enumerate(zip(near_dup_flags, min_hams))
                     if (not f) and mh != -1]
    novel_by_src = Counter(B_records[i]["source"] for i in novel_indices)
    near_by_src = Counter(B_records[i]["source"] for i, f in enumerate(near_dup_flags) if f)
    print("\n[STEP2] novel-set breakdown by source provenance:")
    all_sources = sorted(set(list(novel_by_src) + list(near_by_src)))
    for s in all_sources:
        print(f"  {s:14s} novel={novel_by_src.get(s,0):5d}   near-dup-to-A={near_by_src.get(s,0):5d}")

    step2_payload = {
        "novel_total": len(novel_indices),
        "novel_by_source": dict(novel_by_src),
        "near_dup_by_source": dict(near_by_src),
    }

    # -----------------------------------------------------------
    # STEP 3 — Run ValCNN on novel set
    # -----------------------------------------------------------
    print(f"\n[STEP3] loading ValCNN: {MODEL_PT}")
    ck = torch.load(MODEL_PT, map_location="cpu", weights_only=False)
    model = make_model()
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

    print(f"[STEP3] scoring {len(novel_indices)} novel crops ...")
    scores = np.zeros(len(novel_indices), dtype=np.float32)
    batch_tensors = []
    batch_pos = []
    t0 = time.time()
    with torch.no_grad():
        for k, i in enumerate(novel_indices):
            x = eval_tf(B_records[i]["pil"])
            batch_tensors.append(x)
            batch_pos.append(k)
            if len(batch_tensors) == BATCH:
                bt = torch.stack(batch_tensors)
                logit = model(bt).squeeze(1)
                sc = torch.sigmoid(logit).numpy()
                for pos, s in zip(batch_pos, sc):
                    scores[pos] = s
                batch_tensors, batch_pos = [], []
        if batch_tensors:
            bt = torch.stack(batch_tensors)
            logit = model(bt).squeeze(1)
            sc = torch.sigmoid(logit).numpy()
            for pos, s in zip(batch_pos, sc):
                scores[pos] = s
    print(f"[STEP3] scoring done in {time.time()-t0:.1f}s")

    # Retention at thresholds
    def retention(thr, mask=None):
        s = scores if mask is None else scores[mask]
        if len(s) == 0:
            return 0.0, 0, 0
        kept = int((s >= thr).sum())
        return kept / len(s), kept, len(s)

    novel_sources = np.array([B_records[i]["source"] for i in novel_indices])

    def per_source_retention(thr):
        out = {}
        for s in sorted(set(novel_sources.tolist())):
            mask = (novel_sources == s)
            ret, kept, n = retention(thr, mask)
            out[s] = {"retention": ret, "kept": kept, "n": int(n)}
        return out

    overall_05_ret, kept_05, n_total = retention(0.5)
    overall_op_ret, kept_op, _ = retention(THRESH_OPERATING)

    by_src_05 = per_source_retention(0.5)
    by_src_op = per_source_retention(THRESH_OPERATING)

    # Confidence histogram (bins matching usual interpretation)
    bin_edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.837, 0.9, 1.000001]
    hist, _ = np.histogram(scores, bins=bin_edges)
    hist_payload = []
    for i in range(len(hist)):
        hist_payload.append({
            "lo": float(bin_edges[i]),
            "hi": float(bin_edges[i+1]),
            "n": int(hist[i]),
        })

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

    # -----------------------------------------------------------
    # STEP 3 print block
    # -----------------------------------------------------------
    print("\n========== STEP 3: VALCNN RETENTION ON NOVEL SET ==========")
    print(f"novel test crops: {n_total}")
    print(f"\nthreshold = 0.5 (default sigmoid cutoff):")
    print(f"  overall retention: {overall_05_ret*100:.2f}%   ({kept_05}/{n_total})")
    for s, d in by_src_05.items():
        print(f"    {s:14s} retention={d['retention']*100:6.2f}%   ({d['kept']}/{d['n']})")
    print(f"\nthreshold = {THRESH_OPERATING} (deployment operating point):")
    print(f"  overall retention: {overall_op_ret*100:.2f}%   ({kept_op}/{n_total})")
    for s, d in by_src_op.items():
        print(f"    {s:14s} retention={d['retention']*100:6.2f}%   ({d['kept']}/{d['n']})")
    print("\nconfidence distribution of ValCNN drone-scores:")
    for b in hist_payload:
        print(f"  [{b['lo']:.3f}, {b['hi']:.3f})   n={b['n']}")
    print(f"\nscore stats: mean={score_stats['mean']:.3f}  "
          f"median={score_stats['median']:.3f}  "
          f"p05={score_stats['p05']:.3f}  p95={score_stats['p95']:.3f}")
    print("===========================================================")

    # -----------------------------------------------------------
    # STEP 4 — verdict
    # -----------------------------------------------------------
    baseline = 0.9866
    drop_05 = baseline - overall_05_ret
    drop_op = baseline - overall_op_ret
    if overall_op_ret >= 0.95:
        verdict_label = "GENERALISES"
        verdict_msg = (
            "Novel retention >= 95% at the deployment operating point. "
            "ValCNN's drone-recognition generalises to held-out cross-source drones. "
            "Safe in deployment."
        )
    else:
        verdict_label = "OVER-TUNED"
        verdict_msg = (
            "Novel retention < 95% at the deployment operating point. "
            "ValCNN is over-tuned to its training-drone distribution and would "
            "wrongly reject legitimate detections from sources it has not seen. "
            "This is a limitation."
        )

    print("\n========== STEP 4: VERDICT ==========")
    print(f"in-domain baseline (training test set): {baseline*100:.2f}% retention @ {THRESH_OPERATING}")
    print(f"novel retention @ 0.5  : {overall_05_ret*100:.2f}%  (delta={(-drop_05)*100:+.2f}pp)")
    print(f"novel retention @ {THRESH_OPERATING}: {overall_op_ret*100:.2f}%  (delta={(-drop_op)*100:+.2f}pp vs baseline)")
    print(f"VERDICT: {verdict_label}")
    print(verdict_msg)
    print("=====================================")

    # -----------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------
    out = {
        "model_pt": str(MODEL_PT),
        "A_dir": str(A_DIR),
        "B_dir": str(COMB),
        "pad_frac": PAD_FRAC,
        "phash_hamming_threshold": PHASH_HAMMING_THRESHOLD,
        "input_size": INPUT_SIZE,
        "thresholds": {"default": 0.5, "operating": THRESH_OPERATING},
        "step1_leak_check": step1_payload,
        "step2_novel_set": step2_payload,
        "step3_retention": {
            "novel_total": int(n_total),
            "at_0_5": {
                "overall_retention": float(overall_05_ret),
                "kept": int(kept_05),
                "n": int(n_total),
                "by_source": by_src_05,
            },
            "at_operating": {
                "threshold": THRESH_OPERATING,
                "overall_retention": float(overall_op_ret),
                "kept": int(kept_op),
                "n": int(n_total),
                "by_source": by_src_op,
            },
            "score_histogram": hist_payload,
            "score_stats": score_stats,
        },
        "step4_verdict": {
            "in_domain_baseline_at_operating": baseline,
            "novel_retention_at_0_5": float(overall_05_ret),
            "novel_retention_at_operating": float(overall_op_ret),
            "delta_pp_vs_baseline_at_operating": float((overall_op_ret - baseline) * 100),
            "label": verdict_label,
            "message": verdict_msg,
        },
        "wall_seconds": time.time() - t_total,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] {OUT_JSON}")

    # Per-crop CSV: every B crop, with leak flag, novel flag, and ValCNN score
    # if scored
    score_lookup = {ni: float(scores[k]) for k, ni in enumerate(novel_indices)}
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "b_id", "split", "src_image", "box_idx", "source",
            "min_hamming_to_A", "is_near_dup_to_A", "is_novel",
            "valcnn_score", "kept_at_0_5", "kept_at_operating",
        ])
        for i, rec in enumerate(B_records):
            mh = min_hams[i]
            is_near = near_dup_flags[i]
            is_novel = (not is_near) and (mh != -1)
            sc = score_lookup.get(i, "")
            if sc == "":
                kept05 = ""
                keptop = ""
            else:
                kept05 = 1 if sc >= 0.5 else 0
                keptop = 1 if sc >= THRESH_OPERATING else 0
            w.writerow([
                i, rec["split"], rec["src_image"], rec["box_idx"], rec["source"],
                mh, int(is_near), int(is_novel),
                sc, kept05, keptop,
            ])
    print(f"[save] {OUT_CSV}")
    print(f"\n[done] total wall time: {time.time()-t_total:.1f}s")


if __name__ == "__main__":
    main()
