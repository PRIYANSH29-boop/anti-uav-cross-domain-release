"""
Multi-source cross-domain bird-suppression test for ValCNN (ResNet18 of record).

WHY THIS EXISTS
---------------
Session 12 measured cross-domain bird-suppression on a SINGLE novel source
(kakitamedia, n=78, only 10 wild-bird). The paper's headline finding — that the
verifier collapses on unfamiliar birds — currently rests on that one source and
10 images. A reviewer will (rightly) say n=1. This script re-runs the exact
Session-12 methodology over MULTIPLE independent bird sources so the collapse is
shown as a consistent gradient, not a single coarse number.

It is a faithful generalization of scripts/valcnn_crossdomain_suppression.py:
same detector, same ResNet18 verifier, same 128px / ImageNet transforms, same
10%-pad crop, same pHash leak gate (Hamming <= 5). The ONLY additions are:
  (a) a loop over N sources with pluggable annotation adapters,
  (b) the leak gate now also dedupes against the kakitamedia crops (the anchor),
      so no new source can re-introduce overlap with an already-reported set,
  (c) Wilson 95% CIs on every suppression number (mandatory — these n are small).

METHODOLOGY (per source, identical to Session 12)
  STEP 1  run YOLO (yolo11s_combined_960) at conf=0.25, imgsz=960 on bird-only
          images; every detection is a false positive by construction.
  STEP 2  pHash leak check vs {ValCNN train/drone, train/bird, kakitamedia crops}
  STEP 3  score clean FP crops with ResNet18 ValCNN; suppression = frac(score<thr)
  STEP 4  per-source table + gradient + Wilson CIs

RUN
  uav_env\\Scripts\\python.exe scripts\\valcnn_multisource_suppression.py
Runs CPU-or-GPU; on Colab point ROOT at the Drive mount.

>>> FILL IN the SOURCES list below before running. <<<
Each new source must be INDEPENDENT of the training birds (dvb_avionicsdata,
dvb_lanzg) AND of kakitamedia. The script enforces the leak gate automatically,
but choose datasets from non-drone lineages to begin with.
"""
import csv
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import imagehash
from torchvision import models, transforms
from ultralytics import YOLO

# ============================================================================
# PATHS / CONSTANTS  (match valcnn_crossdomain_suppression.py exactly)
# ============================================================================
# ROOT is the project root. Defaults to the local Windows checkout, but can be
# overridden for Colab (where the GPU lives) by exporting UAV_ROOT to the Drive
# mount, e.g. UAV_ROOT=/content/drive/MyDrive/UAV_Project. This is the ONLY
# environment-specific change; the methodology below is untouched.
ROOT = Path(os.environ.get("UAV_ROOT", str(Path(__file__).resolve().parents[1])))
YOLO_PT = ROOT / "models" / "yolo11s_combined_960_seed42_best.pt"
VALCNN_PT = ROOT / "models" / "valcnn_resnet18_best.pt"

# Leak references: new crops must not pHash-match ANY of these.
A_DRONE = ROOT / "datasets" / "valcnn" / "train" / "drone"
A_BIRD = ROOT / "datasets" / "valcnn" / "train" / "bird"
KAKITA_CROPS = ROOT / "datasets" / "valcnn" / "crossdomain_neg_raw"  # Session-12 anchor crops

OUT_DIR = ROOT / "outputs"
OUT_JSON = OUT_DIR / "valcnn_multisource_suppression.json"
OUT_CSV = OUT_DIR / "valcnn_multisource_suppression.csv"          # per-crop
OUT_TABLE = OUT_DIR / "valcnn_multisource_table.csv"              # per-source summary
CROP_ROOT = ROOT / "datasets" / "valcnn" / "multisource_neg_raw"  # harvested crops per source

YOLO_CONF = 0.25
YOLO_IMGSZ = 960
PAD_FRAC = 0.10
BIRD_OVERLAP_IOU = 0.10
PHASH_HAMMING_THRESHOLD = 5
INPUT_SIZE = 128
BATCH = 32
THRESH_DEFAULT = 0.5        # operating threshold (Session-12 decision)
THRESH_OPERATING = 0.837    # reported alongside for comparison
SAMPLE_LIMIT = 500          # cap images/source for runtime; raise for final run
SEED = 42

# ============================================================================
# SOURCES — FILL THIS IN
# ============================================================================
# annotation adapters (set "ann"):
#   "none_all_bird" : folder of bird-only images, no boxes. Every YOLO det is an
#                     FP; all tagged bird-confirmed (label from "species" key).
#                     Simplest — works for any pure-bird image folder.
#   "cub200"        : CUB-200-2011 layout. Needs images.txt + bounding_boxes.txt.
#                     Set ann_images_txt, ann_bbox_txt, images_dir (the images/).
#   "coco_list"     : kakitamedia-style JSON list [{path,bbox:[[x,y,w,h]..],label:[..]}].
#                     Set ann_path + images_dir. (Lets you re-run the anchor here.)
#
# Choose sources independent of training birds AND kakitamedia. Suggested:
#   - kakitamedia (anchor)        : re-run via coco_list so it sits on the same table
#   - a non-drone flying-bird set : deployment-representative, clean provenance
#   - CUB-200-2011 / NABirds      : generic perched-bird LOWER BOUND (frame as worst-case)
SOURCES = [
    # --- ANCHOR (re-run Session-12 source on the same table) ---
    {
        "name": "kakitamedia",
        "ann": "coco_list",
        "images_dir": ROOT / "datasets" / "crossdomain_bird_test" / "images",
        "ann_path": ROOT / "datasets" / "crossdomain_bird_test" / "annotations" / "train.json",
        "framing": "deployment-representative (drone-shot novel birds)",
    },
    # --- NEW SOURCE 1: FBD-SV-2024 small flying birds in surveillance video ---
    # Nature Scientific Data 2025 (arXiv:2409.00317), CC BY 4.0. Surveillance-
    # camera lineage — independent of WOSDETC/Drone-vs-Bird, dvb_*, kakitamedia.
    # Frames are flattened into a plain folder by the Colab prep cell; the prep
    # keeps only bird-bearing frames when VOC annotations are present, so every
    # YOLO detection here is a genuine bird FP (the none_all_bird assumption).
    {
        "name": "fbd_sv2024",
        "ann": "none_all_bird",
        "images_dir": ROOT / "datasets" / "crossdomain_birds" / "fbd_sv2024" / "images",
        "species": "wild_bird",
        "framing": "deployment-representative small flying birds (surveillance video, non-drone)",
    },
    # --- NEW SOURCE 2: CUB-200-2011 generic-bird lower bound ---
    # Caltech-UCSD Birds 200-2011 (CNS-TR-2011-001), non-commercial research use.
    # Mostly large/perched birds -> detector may fire rarely; reported as an
    # honest worst-case lower bound, flagged inconclusive if <~30 clean crops.
    {
        "name": "cub200",
        "ann": "cub200",
        "images_dir": ROOT / "datasets" / "crossdomain_birds" / "CUB_200_2011" / "images",
        "ann_images_txt": ROOT / "datasets" / "crossdomain_birds" / "CUB_200_2011" / "images.txt",
        "ann_bbox_txt": ROOT / "datasets" / "crossdomain_birds" / "CUB_200_2011" / "bounding_boxes.txt",
        "framing": "UNCONSTRAINED WORST-CASE — perched/diverse, NOT deployment-representative",
    },
]

# ============================================================================
# HELPERS (lifted verbatim from valcnn_crossdomain_suppression.py)
# ============================================================================
def iou_xywh(a, b):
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


def phash_uint64(h):
    bits = h.hash.flatten().astype(np.uint8)
    v = np.uint64(0)
    for b in bits:
        v = (v << np.uint64(1)) | np.uint64(int(b))
    return v


def hash_dir(dirpath: Path):
    if not dirpath.exists():
        print(f"[warn] leak-ref dir missing (skipping): {dirpath}")
        return []
    files = sorted(p for p in dirpath.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out = []
    for p in files:
        try:
            out.append(imagehash.phash(Image.open(p).convert("RGB")))
        except Exception as e:
            print(f"[warn] phash failed for {p.name}: {e}")
    return out


def wilson_ci(k, n, z=1.96):
    """Wilson 95% CI for a binomial proportion. Returns (lo, hi)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# ============================================================================
# ANNOTATION ADAPTERS  -> return list of {"path": Path, "boxes": [(x,y,w,h,label)]}
# ============================================================================
def load_none_all_bird(src):
    """Folder of bird-only images, no GT boxes. All dets become bird-confirmed."""
    d = Path(src["images_dir"])
    species = src.get("species", "wild_bird")
    files = sorted(p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return [{"path": p, "boxes": [], "species_fallback": species} for p in files]


def load_cub200(src):
    """CUB-200-2011: images.txt (id rel/path) + bounding_boxes.txt (id x y w h)."""
    imgs_dir = Path(src["images_dir"])
    id2rel = {}
    with open(src["ann_images_txt"]) as f:
        for line in f:
            i, rel = line.strip().split(" ", 1)
            id2rel[i] = rel
    id2box = {}
    with open(src["ann_bbox_txt"]) as f:
        for line in f:
            parts = line.strip().split()
            i = parts[0]
            x, y, w, h = (float(v) for v in parts[1:5])
            id2box[i] = (x, y, w, h)
    out = []
    for i, rel in id2rel.items():
        p = imgs_dir / rel
        if not p.exists():
            continue
        box = id2box.get(i)
        boxes = [(box[0], box[1], box[2], box[3], "bird")] if box else []
        out.append({"path": p, "boxes": boxes, "species_fallback": "bird"})
    return out


def load_coco_list(src):
    """kakitamedia-style JSON list: [{path:'a/b.jpg', bbox:[[x,y,w,h]..], label:[..]}]."""
    imgs_root = Path(src["images_dir"])
    with open(src["ann_path"]) as f:
        annot = json.load(f)

    def resolve(p_str):
        parts = p_str.split("/")
        if len(parts) == 2:
            a, b = parts
            for cand in (imgs_root / a / b, imgs_root / a / a / b):
                if cand.exists():
                    return cand
        cand = imgs_root / p_str
        return cand if cand.exists() else None

    out = []
    for e in annot:
        rp = resolve(e["path"])
        if rp is None:
            continue
        boxes = []
        for bb, lab in zip(e.get("bbox", []), e.get("label", [])):
            x, y, w, h = bb
            boxes.append((x, y, w, h, lab))
        out.append({"path": rp, "boxes": boxes, "species_fallback": "bird"})
    return out


ADAPTERS = {
    "none_all_bird": load_none_all_bird,
    "cub200": load_cub200,
    "coco_list": load_coco_list,
}


# ============================================================================
# CORE: harvest + leak-check + score one source
# ============================================================================
def evaluate_source(src, yolo, model, eval_tf, leak_uints, drone_split, rng):
    name = src["name"]
    print(f"\n{'='*70}\n[SOURCE] {name}   ({src.get('framing','')})\n{'='*70}")
    records = ADAPTERS[src["ann"]](src)
    if not records:
        print(f"[{name}] no resolvable images — check paths. SKIPPING.")
        return None
    if len(records) > SAMPLE_LIMIT:
        records = rng.sample(records, SAMPLE_LIMIT)
    records.sort(key=lambda r: str(r["path"]))
    print(f"[{name}] images: {len(records)}")

    crop_dir = CROP_ROOT / name
    crop_dir.mkdir(parents=True, exist_ok=True)

    # ---- STEP 1: YOLO FP harvest ----
    fp = []
    n_dets = 0
    n_imgs_det = 0
    for ii, rec in enumerate(records):
        try:
            img = Image.open(rec["path"]).convert("RGB")
        except Exception as e:
            print(f"[warn] open {rec['path']}: {e}")
            continue
        W, H = img.size
        res = yolo.predict(source=img, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        n_imgs_det += 1
        gt = [{"box": (b[0], b[1], b[2], b[3]), "label": b[4]} for b in rec["boxes"]]
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        for di in range(len(xyxy)):
            x1, y1, x2, y2 = (float(v) for v in xyxy[di])
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            det = (x1, y1, bw, bh)
            best_iou, best_label = 0.0, None
            for g in gt:
                iou = iou_xywh(det, g["box"])
                if iou > best_iou:
                    best_iou, best_label = iou, g["label"]
            # no-GT sources: treat every FP as bird-confirmed w/ fallback species
            if not gt:
                bird_overlap, best_label = True, rec.get("species_fallback", "bird")
            else:
                bird_overlap = best_iou >= BIRD_OVERLAP_IOU
            px, py = PAD_FRAC * bw, PAD_FRAC * bh
            cx1 = max(0, int(round(x1 - px))); cy1 = max(0, int(round(y1 - py)))
            cx2 = min(W, int(round(x2 + px))); cy2 = min(H, int(round(y2 + py)))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            sub = str(rec["path"].name).replace(".jpg", "").replace(".jpeg", "").replace(".png", "")
            fn = f"{name}__{sub}__det{di}_conf{conf[di]:.2f}.jpg"
            cp = crop_dir / fn
            img.crop((cx1, cy1, cx2, cy2)).save(cp, "JPEG", quality=92)
            fp.append({
                "source": name, "image": str(rec["path"]), "crop_file": fn, "crop_path": str(cp),
                "conf": float(conf[di]), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "bird_overlap": bool(bird_overlap), "best_iou_to_bird": float(best_iou),
                "best_label": best_label,
            })
            n_dets += 1
        if (ii + 1) % 50 == 0:
            print(f"  [{name}] {ii+1}/{len(records)} imgs, FPs={n_dets}")
    print(f"[{name}] images-with-det={n_imgs_det}  FP detections={n_dets}")
    if n_dets == 0:
        print(f"[{name}] detector produced zero FPs — nothing to score. SKIPPING.")
        return None

    # ---- STEP 2: leak gate (training birds + drones + kakitamedia) ----
    leaks = 0
    for r in fp:
        try:
            h = imagehash.phash(Image.open(r["crop_path"]).convert("RGB"))
        except Exception:
            r["min_hamming"] = -1; r["is_leak"] = False; continue
        v = phash_uint64(h)
        xor = np.bitwise_xor(leak_uints, v)
        pc = np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        mh = int(pc.min())
        r["min_hamming"] = mh
        r["is_leak"] = mh <= PHASH_HAMMING_THRESHOLD
        if r["is_leak"]:
            leaks += 1
    clean = [r for r in fp if not r["is_leak"]]
    print(f"[{name}] leaks dropped (h<=5): {leaks}   clean crops: {len(clean)}")
    if not clean:
        print(f"[{name}] all crops leaked — source overlaps known data. SKIPPING.")
        return None

    # ---- STEP 3: ValCNN scoring ----
    scores = np.zeros(len(clean), dtype=np.float32)
    bt, bp = [], []
    with torch.no_grad():
        for k, r in enumerate(clean):
            try:
                x = eval_tf(Image.open(r["crop_path"]).convert("RGB"))
            except Exception:
                scores[k] = -1; continue
            bt.append(x); bp.append(k)
            if len(bt) == BATCH:
                sc = torch.sigmoid(model(torch.stack(bt)).squeeze(1)).numpy()
                for pos, s in zip(bp, sc):
                    scores[pos] = s
                bt, bp = [], []
        if bt:
            sc = torch.sigmoid(model(torch.stack(bt)).squeeze(1)).numpy()
            for pos, s in zip(bp, sc):
                scores[pos] = s
    for k, r in enumerate(clean):
        r["valcnn_score"] = float(scores[k])

    def supp(thr):
        k = int((scores < thr).sum()); n = len(scores)
        lo, hi = wilson_ci(k, n)
        return {"suppression": k / n if n else 0.0, "suppressed": k, "n": n,
                "wilson_lo": lo, "wilson_hi": hi}

    s05, sop = supp(THRESH_DEFAULT), supp(THRESH_OPERATING)
    # per-species
    labels = [r["best_label"] for r in clean if r["bird_overlap"]]
    per_species = {}
    for lab in sorted(set(labels)):
        idx = np.array([r["bird_overlap"] and r["best_label"] == lab for r in clean])
        sc = scores[idx]
        if len(sc):
            k = int((sc < THRESH_DEFAULT).sum())
            lo, hi = wilson_ci(k, len(sc))
            per_species[lab] = {"suppression_at_0_5": k / len(sc), "n": int(len(sc)),
                                "wilson_lo": lo, "wilson_hi": hi}

    print(f"[{name}] suppression @0.5  : {s05['suppression']*100:5.1f}%  "
          f"({s05['suppressed']}/{s05['n']})  CI[{s05['wilson_lo']*100:.0f},{s05['wilson_hi']*100:.0f}]")
    print(f"[{name}] suppression @0.837: {sop['suppression']*100:5.1f}%  "
          f"({sop['suppressed']}/{sop['n']})  CI[{sop['wilson_lo']*100:.0f},{sop['wilson_hi']*100:.0f}]")
    for lab, d in per_species.items():
        print(f"        {lab:12s} @0.5 {d['suppression_at_0_5']*100:5.1f}%  (n={d['n']})")

    return {"name": name, "framing": src.get("framing", ""),
            "n_images": len(records), "n_fp": n_dets, "n_leaks": leaks,
            "n_clean": len(clean), "at_0_5": s05, "at_0_837": sop,
            "per_species": per_species, "records": clean}


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CROP_ROOT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    active = [s for s in SOURCES if Path(s["images_dir"]).exists()]
    if not active:
        print("[ABORT] No SOURCES have an existing images_dir. Fill in SOURCES and "
              "download the datasets first. See the header + plan for which sets.")
        return
    print(f"[init] active sources: {[s['name'] for s in active]}")

    # leak references
    print("[init] hashing leak references (train drone+bird + kakitamedia crops)...")
    A_drone_h = hash_dir(A_DRONE)
    A_bird_h = hash_dir(A_BIRD)
    kak_h = hash_dir(KAKITA_CROPS)
    drone_split = len(A_drone_h)
    leak_uints = np.array([phash_uint64(h) for h in (A_drone_h + A_bird_h + kak_h)], dtype=np.uint64)
    print(f"[init] leak refs: drone={len(A_drone_h)} bird={len(A_bird_h)} kakita={len(kak_h)}")

    # models
    print(f"[init] YOLO: {YOLO_PT}")
    yolo = YOLO(str(YOLO_PT))
    print(f"[init] ValCNN(ResNet18): {VALCNN_PT}")
    ck = torch.load(VALCNN_PT, map_location="cpu", weights_only=False)
    model = make_valcnn()
    if isinstance(ck, dict) and "model_state" in ck:
        model.load_state_dict(ck["model_state"])
    elif isinstance(ck, dict) and "state_dict" in ck:
        model.load_state_dict(ck["state_dict"])
    else:
        model.load_state_dict(ck)
    model.eval()
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    results = []
    for src in active:
        r = evaluate_source(src, yolo, model, eval_tf, leak_uints, drone_split, rng)
        if r:
            results.append(r)

    # ---- gradient table ----
    print(f"\n{'='*70}\nMULTI-SOURCE BIRD-SUPPRESSION GRADIENT (ResNet18, operating @0.5)\n{'='*70}")
    print(f"{'source':22s} {'n_clean':>8s} {'@0.5':>8s} {'95% CI':>14s}  framing")
    for r in sorted(results, key=lambda x: x["at_0_5"]["suppression"], reverse=True):
        ci = f"[{r['at_0_5']['wilson_lo']*100:.0f},{r['at_0_5']['wilson_hi']*100:.0f}]"
        print(f"{r['name']:22s} {r['at_0_5']['n']:>8d} "
              f"{r['at_0_5']['suppression']*100:>7.1f}% {ci:>14s}  {r['framing']}")
    print("Lower suppression on more visually-diverse/generic birds = the coherence gradient.")

    # ---- save ----
    payload = {
        "valcnn_pt": str(VALCNN_PT), "yolo_pt": str(YOLO_PT),
        "thresholds": {"operating": THRESH_DEFAULT, "comparison": THRESH_OPERATING},
        "leak_threshold_hamming": PHASH_HAMMING_THRESHOLD,
        "leak_refs": {"train_drone": len(A_drone_h), "train_bird": len(A_bird_h),
                      "kakitamedia_crops": len(kak_h)},
        "input_size": INPUT_SIZE, "yolo_conf": YOLO_CONF, "yolo_imgsz": YOLO_IMGSZ,
        "sample_limit": SAMPLE_LIMIT, "seed": SEED,
        "sources": [{k: v for k, v in r.items() if k != "records"} for r in results],
        "wall_seconds": time.time() - t0,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[save] {OUT_JSON}")

    with open(OUT_TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "n_images", "n_fp", "n_leaks", "n_clean",
                    "supp_0_5", "supp_0_5_lo", "supp_0_5_hi",
                    "supp_0_837", "supp_0_837_lo", "supp_0_837_hi", "framing"])
        for r in results:
            a, b = r["at_0_5"], r["at_0_837"]
            w.writerow([r["name"], r["n_images"], r["n_fp"], r["n_leaks"], r["n_clean"],
                        f"{a['suppression']:.4f}", f"{a['wilson_lo']:.4f}", f"{a['wilson_hi']:.4f}",
                        f"{b['suppression']:.4f}", f"{b['wilson_lo']:.4f}", f"{b['wilson_hi']:.4f}",
                        r["framing"]])
    print(f"[save] {OUT_TABLE}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "image", "crop_file", "conf", "bird_overlap",
                    "best_iou_to_bird", "best_label", "min_hamming", "is_leak", "valcnn_score"])
        for r in results:
            for c in r["records"]:
                w.writerow([c["source"], c["image"], c["crop_file"], f"{c['conf']:.4f}",
                            int(c["bird_overlap"]), f"{c['best_iou_to_bird']:.4f}",
                            c["best_label"] or "", c.get("min_hamming", ""),
                            int(c.get("is_leak", False)), c.get("valcnn_score", "")])
    print(f"[save] {OUT_CSV}")
    print(f"\n[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
