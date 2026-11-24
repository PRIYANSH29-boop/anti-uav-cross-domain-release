"""
STEP 0 remediation — drop Det-Fly file IDs 102950..103170 from all splits of
det_fly_yolo/ to neutralise the DUT-test-image leakage reported in
_audit_archive/session11_pretrain/_dut_leak_check.csv.

Three known direct-leakage files at hamming=4 to dut/test/01042.jpg:
    0102988.jpg, 0103102.jpg, 0103130.jpg
We drop a wider neighbourhood (102950..103170 = 221 IDs) to be safe against
undetected near-duplicates within the same flight segment.

Writes a CSV log of every file removed (split + filename + image-and-label).
Does NOT touch the source VOC dataset under datasets/_incoming/det_fly/.
"""

from __future__ import annotations

import os
import csv
import time
from pathlib import Path

YOLO_ROOT = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "datasets/det_fly_yolo")
LOG = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "_audit_archive/session11_pretrain/_det_fly_dut_leak_dropped.csv")

ID_LO = 102950
ID_HI = 103170
SPLITS = ("train", "val", "test")


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        img_dir = YOLO_ROOT / split / "images"
        lbl_dir = YOLO_ROOT / split / "labels"
        if not img_dir.exists():
            print(f"  WARN: {img_dir} missing")
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() != ".jpg":
                continue
            try:
                stem_int = int(p.stem)
            except ValueError:
                continue
            if not (ID_LO <= stem_int <= ID_HI):
                continue
            lbl = lbl_dir / f"{p.stem}.txt"
            row = {
                "split": split,
                "image_path": str(p.relative_to(YOLO_ROOT)),
                "label_path": str(lbl.relative_to(YOLO_ROOT)) if lbl.exists() else "",
                "stem_id": stem_int,
                "image_existed": p.exists(),
                "label_existed": lbl.exists(),
            }
            p.unlink()
            if lbl.exists():
                lbl.unlink()
            rows.append(row)
    print(f"  dropped: {len(rows)} files across splits")
    by_split = {s: sum(1 for r in rows if r['split'] == s) for s in SPLITS}
    for s, n in by_split.items():
        print(f"    {s}: {n}")

    with open(LOG, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "image_path", "label_path", "stem_id", "image_existed", "label_existed"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n  log: {LOG}")
    print(f"  timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
