"""
Extract Halmstad DRONE-class video frames to YOLO format.

- 1-in-15 frame sampling (30 fps source -> 2 effective fps).
- DRONE class only (single class id 0).
- IR and V kept as SEPARATE datasets:
    datasets/halmstad_ir_yolo/all/{images,labels}/
    datasets/halmstad_v_yolo/all/{images,labels}/

  (No train/val/test split. The 'all' subdir is a placeholder so the
   existing leakage-check tooling can find images under {root}/all/images/.)

Source:
  datasets/_incoming/halmstad/.../Data/Video_IR/IR_DRONE_*.mp4 + *_LABELS.mat
  datasets/_incoming/halmstad/.../Data/Video_V/V_DRONE_*.mp4   + *_LABELS.mat

Per-frame bboxes decoded via mcos-decoder (no MATLAB needed). Frames where the
.mat says bbox=None (no drone target) are skipped.

Logs:
  _audit_archive/session11_pretrain/_halmstad_ir_conversion_log.csv
  _audit_archive/session11_pretrain/_halmstad_v_conversion_log.csv
"""

from __future__ import annotations

import os
import csv
import sys
import time
from pathlib import Path

import cv2
from mcos_decoder import load_groundtruth


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
HALMSTAD_DATA = (
    PROJECT_ROOT / "datasets" / "_incoming" / "halmstad"
    / "DroneDetectionThesis-Drone-detection-dataset-e7a6eaf" / "Data"
)
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_EVERY = 15

MODALITIES = {
    "ir": {
        "src_subdir": "Video_IR",
        "video_glob": "IR_DRONE_*.mp4",
        "out_root": PROJECT_ROOT / "datasets" / "halmstad_ir_yolo",
        "log": AUDIT_DIR / "_halmstad_ir_conversion_log.csv",
    },
    "v": {
        "src_subdir": "Video_V",
        "video_glob": "V_DRONE_*.mp4",
        "out_root": PROJECT_ROOT / "datasets" / "halmstad_v_yolo",
        "log": AUDIT_DIR / "_halmstad_v_conversion_log.csv",
    },
}


def clip01(v):
    if v < 0.0:
        return 0.0, 1
    if v > 1.0:
        return 1.0, 1
    return v, 0


def process_video(mp4_path: Path, mat_path: Path, out_img: Path, out_lbl: Path):
    """Return (extracted_count, skipped_empty, skipped_degenerate, total_clips, parse_err_str_or_None)."""
    try:
        bboxes = load_groundtruth(str(mat_path))
    except Exception as e:
        return 0, 0, 0, 0, f"mat-decode-failed: {e}"

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return 0, 0, 0, 0, "video-open-failed"

    w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_use = min(n_video, len(bboxes))

    extracted = 0
    skipped_empty = 0
    skipped_degenerate = 0
    total_clips = 0

    fi = 0
    while fi < n_use:
        ret, frame = cap.read()
        if not ret:
            break
        if fi % SAMPLE_EVERY == 0:
            bb = bboxes[fi]
            if bb is None:
                skipped_empty += 1
            else:
                x, y, bw, bh = bb
                if bw <= 0 or bh <= 0:
                    skipped_degenerate += 1
                else:
                    cx = (x + bw / 2.0) / w_img
                    cy = (y + bh / 2.0) / h_img
                    w_n = bw / w_img
                    h_n = bh / h_img
                    cx, c1 = clip01(cx); cy, c2 = clip01(cy)
                    w_n, c3 = clip01(w_n); h_n, c4 = clip01(h_n)
                    total_clips += (c1 + c2 + c3 + c4)
                    if w_n <= 0 or h_n <= 0:
                        skipped_degenerate += 1
                    else:
                        stem = f"{mp4_path.stem}_f{fi:05d}"
                        img_out = out_img / f"{stem}.jpg"
                        lbl_out = out_lbl / f"{stem}.txt"
                        cv2.imwrite(str(img_out), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        lbl_out.write_text(f"0 {cx:.6f} {cy:.6f} {w_n:.6f} {h_n:.6f}\n", encoding="utf-8")
                        extracted += 1
        fi += 1
    cap.release()
    return extracted, skipped_empty, skipped_degenerate, total_clips, None


def process_modality(modality: str):
    cfg = MODALITIES[modality]
    src_dir = HALMSTAD_DATA / cfg["src_subdir"]
    out_root = cfg["out_root"]
    out_img = out_root / "all" / "images"
    out_lbl = out_root / "all" / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    videos = sorted(src_dir.glob(cfg["video_glob"]))
    print(f"\n=== Modality: {modality.upper()} ({len(videos)} DRONE videos) ===", flush=True)
    print(f"  src:  {src_dir}", flush=True)
    print(f"  out:  {out_root}", flush=True)

    log_rows = []
    total_extracted = 0
    total_empty = 0
    total_degen = 0
    total_clips = 0
    video_errors = 0
    t0 = time.time()

    for i, mp4 in enumerate(videos, 1):
        mat = mp4.parent / f"{mp4.stem}_LABELS.mat"
        if not mat.exists():
            video_errors += 1
            log_rows.append({"video": mp4.name, "result": "missing-mat",
                             "extracted": 0, "skipped_empty": 0, "skipped_degenerate": 0, "clips": 0})
            continue
        extracted, empty, degen, clips, err = process_video(mp4, mat, out_img, out_lbl)
        if err:
            video_errors += 1
            log_rows.append({"video": mp4.name, "result": err,
                             "extracted": extracted, "skipped_empty": empty,
                             "skipped_degenerate": degen, "clips": clips})
        else:
            log_rows.append({"video": mp4.name, "result": "ok",
                             "extracted": extracted, "skipped_empty": empty,
                             "skipped_degenerate": degen, "clips": clips})
        total_extracted += extracted
        total_empty += empty
        total_degen += degen
        total_clips += clips
        if i % 25 == 0 or i == len(videos):
            elapsed = time.time() - t0
            print(f"  [{i}/{len(videos)}]  extracted={total_extracted} empty={total_empty} ({elapsed:.1f}s)", flush=True)

    # data.yaml
    yaml_text = f"""# Auto-generated for halmstad {modality.upper()} (DRONE class)
path: {str(out_root).replace(chr(92), '/')}
train: all/images
val: all/images
test: all/images
nc: 1
names:
  - drone
"""
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # log
    with open(cfg["log"], "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["video", "result", "extracted", "skipped_empty", "skipped_degenerate", "clips"])
        wr.writeheader()
        wr.writerows(log_rows)

    print(f"\n  SUMMARY {modality.upper()}:", flush=True)
    print(f"    videos processed:       {len(videos)}", flush=True)
    print(f"    video errors:           {video_errors}", flush=True)
    print(f"    frames extracted:       {total_extracted}", flush=True)
    print(f"    frames skipped empty:   {total_empty}", flush=True)
    print(f"    frames skipped degen:   {total_degen}", flush=True)
    print(f"    bbox clip events:       {total_clips}", flush=True)
    print(f"    log: {cfg['log']}", flush=True)
    print(f"    data.yaml: {out_root / 'data.yaml'}", flush=True)
    return total_extracted


def main():
    print("=" * 70, flush=True)
    print("HALMSTAD EXTRACTION -> YOLO (1-in-15, DRONE only, IR+V separate)", flush=True)
    print("=" * 70, flush=True)

    for modality in ("ir", "v"):
        process_modality(modality)

    print("\nDONE.", flush=True)


if __name__ == "__main__":
    main()
