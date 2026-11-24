"""
Convert Det-Fly or TIB-Net (Pascal VOC) to YOLO format with stratified 70/20/10 split.

Usage:
    python convert_voc_to_yolo.py det_fly
    python convert_voc_to_yolo.py tib_net

Behaviour:
- Walks source Annotations/ subtree, finds paired JPEGImages/.
- Parses bbox xmin/ymin/xmax/ymax + class.
- Opens the JPG to get the ACTUAL decoded dimensions (XML <size> is ignored
  because the user flagged the Det-Fly 4K JPEGs as potentially having
  inconsistent <size> metadata).
- Converts to YOLO normalised (cx, cy, w, h).
- Clips out-of-bounds bboxes to [0, 1], logs clip count per image.
- Skips XMLs with no UAV objects, logs to conversion-log CSV.
- Skips XMLs whose paired JPG is missing, logs as orphan.
- 70/20/10 stratified split by image (single-class single-instance datasets,
  so stratification is effectively a seeded shuffle). seed=42.
- Hardlinks images into the YOLO output tree where possible (saves 14 GB
  for Det-Fly); falls back to copy if hardlink unsupported.
- Writes data.yaml at the dataset root.

Outputs:
    datasets/<name>_yolo/
        train/images/*.jpg
        train/labels/*.txt
        val/images/*.jpg
        val/labels/*.txt
        test/images/*.jpg
        test/labels/*.txt
        data.yaml
    _audit_archive/session11_pretrain/_<name>_conversion_log.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "det_fly": {
        "src_root": PROJECT_ROOT / "datasets" / "_incoming" / "det_fly",
        "ann_glob": "Annotations/**/*.xml",  # nested 010/ + 020/
        "img_subdir": "JPEGImages",
        "class_match": {"uav", "drone"},  # lower-cased comparison
        "dst_root": PROJECT_ROOT / "datasets" / "det_fly_yolo",
    },
    "tib_net": {
        "src_root": PROJECT_ROOT / "datasets" / "_incoming" / "tib_net",
        "ann_glob": "Annotations/*.xml",  # flat
        "img_subdir": "JPEGImages",
        "class_match": {"uav", "drone"},
        "dst_root": PROJECT_ROOT / "datasets" / "tib_net_yolo",
    },
}

SPLITS = ("train", "val", "test")
SPLIT_RATIOS = (0.70, 0.20, 0.10)
SEED = 42


def parse_voc(xml_path: Path, class_match: set[str]):
    """Return (objs, parse_error_str_or_None). objs = list of (xmin, ymin, xmax, ymax)."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        return [], f"xml-parse-failed: {e}"
    objs = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        bb_node = obj.find("bndbox")
        if name_node is None or bb_node is None:
            continue
        cls = (name_node.text or "").strip().lower()
        if cls not in class_match:
            continue
        try:
            xmin = float(bb_node.find("xmin").text)
            ymin = float(bb_node.find("ymin").text)
            xmax = float(bb_node.find("xmax").text)
            ymax = float(bb_node.find("ymax").text)
        except (AttributeError, TypeError, ValueError) as e:
            continue
        objs.append((xmin, ymin, xmax, ymax))
    return objs, None


def find_paired_jpg(xml_path: Path, src_root: Path, img_subdir: str) -> Optional[Path]:
    """Find the paired JPG in JPEGImages/ that matches the XML stem.

    For Det-Fly the XML lives in Annotations/<sub>/<stem>.xml — JPG in
    JPEGImages/<sub>/<stem>.jpg. For TIB-Net both are flat.
    """
    rel = xml_path.relative_to(src_root / "Annotations")
    jpg_path = src_root / img_subdir / rel.with_suffix(".jpg")
    if jpg_path.exists():
        return jpg_path
    # fallback: search whole img tree by stem (slower; used if path mirror differs)
    matches = list((src_root / img_subdir).rglob(f"{xml_path.stem}.jpg"))
    if matches:
        return matches[0]
    return None


def get_image_dims(img_path: Path):
    """Open the JPG, return (w, h) from the actual decoded image."""
    try:
        with Image.open(img_path) as im:
            return im.width, im.height
    except Exception as e:
        return None


def voc_box_to_yolo(xmin, ymin, xmax, ymax, w_img, h_img):
    """Return (cx, cy, w, h) normalised + clip_count (0 or >=1 if clipping happened)."""
    cx = (xmin + xmax) / 2.0 / w_img
    cy = (ymin + ymax) / 2.0 / h_img
    bw = (xmax - xmin) / w_img
    bh = (ymax - ymin) / h_img
    clipped = 0
    def _clip(v):
        nonlocal clipped
        if v < 0.0:
            clipped += 1
            return 0.0
        if v > 1.0:
            clipped += 1
            return 1.0
        return v
    cx = _clip(cx)
    cy = _clip(cy)
    bw = _clip(bw)
    bh = _clip(bh)
    return cx, cy, bw, bh, clipped


def link_or_copy(src: Path, dst: Path):
    """Try hardlink (free), fall back to copy. Returns 'link' or 'copy'."""
    if dst.exists():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        import shutil
        shutil.copy2(src, dst)
        return "copy"


def split_indices(n: int, ratios=SPLIT_RATIOS, seed=SEED):
    """Return dict {split: [indices...]}, seeded shuffle."""
    rng = random.Random(seed)
    idxs = list(range(n))
    rng.shuffle(idxs)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    n_test = n - n_train - n_val
    return {
        "train": idxs[:n_train],
        "val": idxs[n_train:n_train + n_val],
        "test": idxs[n_train + n_val:],
    }, (n_train, n_val, n_test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(CONFIGS.keys()))
    args = ap.parse_args()

    cfg = CONFIGS[args.name]
    src = cfg["src_root"]
    dst = cfg["dst_root"]
    log_path = AUDIT_DIR / f"_{args.name}_conversion_log.csv"

    print("=" * 70)
    print(f"VOC -> YOLO conversion: {args.name}")
    print(f"  src: {src}")
    print(f"  dst: {dst}")
    print(f"  log: {log_path}")
    print("=" * 70)

    # ----- create destination tree
    for split in SPLITS:
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)

    # ----- enumerate XMLs
    print("\n[1/4] Enumerating XMLs...")
    xml_files = sorted((src).glob(cfg["ann_glob"]))
    print(f"  found {len(xml_files)} XMLs")

    # ----- parse & pair
    print("\n[2/4] Parsing + pairing with JPGs...")
    convertible = []  # list of (xml, jpg, yolo_lines, clip_count, w, h)
    log_rows = []
    skipped_no_obj = 0
    skipped_no_jpg = 0
    skipped_parse_err = 0
    skipped_jpg_unreadable = 0
    total_clipped = 0

    t0 = time.time()
    for i, xml_p in enumerate(xml_files, 1):
        if i % 1000 == 0 or i == len(xml_files):
            print(f"  [{i}/{len(xml_files)}]  ({time.time()-t0:.1f}s elapsed)")
        objs, err = parse_voc(xml_p, cfg["class_match"])
        if err:
            skipped_parse_err += 1
            log_rows.append({"xml": str(xml_p.relative_to(src)), "reason": err, "clip_count": 0})
            continue
        if not objs:
            skipped_no_obj += 1
            log_rows.append({"xml": str(xml_p.relative_to(src)), "reason": "no-uav-objects", "clip_count": 0})
            continue
        jpg_p = find_paired_jpg(xml_p, src, cfg["img_subdir"])
        if jpg_p is None:
            skipped_no_jpg += 1
            log_rows.append({"xml": str(xml_p.relative_to(src)), "reason": "no-matching-jpg", "clip_count": 0})
            continue
        dims = get_image_dims(jpg_p)
        if dims is None:
            skipped_jpg_unreadable += 1
            log_rows.append({"xml": str(xml_p.relative_to(src)), "reason": "jpg-unreadable", "clip_count": 0})
            continue
        w_img, h_img = dims
        yolo_lines = []
        clips_this_img = 0
        for xmin, ymin, xmax, ymax in objs:
            cx, cy, bw, bh, clips = voc_box_to_yolo(xmin, ymin, xmax, ymax, w_img, h_img)
            clips_this_img += clips
            if bw <= 0 or bh <= 0:
                continue  # degenerate bbox
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if not yolo_lines:
            skipped_no_obj += 1
            log_rows.append({"xml": str(xml_p.relative_to(src)), "reason": "all-bboxes-degenerate", "clip_count": clips_this_img})
            continue
        total_clipped += clips_this_img
        convertible.append((xml_p, jpg_p, yolo_lines, clips_this_img, w_img, h_img))

    print(f"\n  convertible: {len(convertible)}")
    print(f"  skipped:")
    print(f"    no UAV objects:    {skipped_no_obj}")
    print(f"    no matching JPG:   {skipped_no_jpg}")
    print(f"    XML parse error:   {skipped_parse_err}")
    print(f"    JPG unreadable:    {skipped_jpg_unreadable}")
    print(f"  total bbox-clip events: {total_clipped}")

    # ----- split
    print("\n[3/4] Stratified 70/20/10 split (seed=42)...")
    splits_idx, (n_tr, n_va, n_te) = split_indices(len(convertible))
    print(f"  train: {n_tr}  val: {n_va}  test: {n_te}")

    # ----- write outputs
    print("\n[4/4] Writing YOLO labels + linking images...")
    link_count = 0
    copy_count = 0
    skip_count = 0
    for split, idxs in splits_idx.items():
        for i, k in enumerate(idxs, 1):
            xml_p, jpg_p, yolo_lines, clips, w_img, h_img = convertible[k]
            stem = jpg_p.stem
            img_dst = dst / split / "images" / f"{stem}.jpg"
            lbl_dst = dst / split / "labels" / f"{stem}.txt"
            result = link_or_copy(jpg_p, img_dst)
            if result == "link":
                link_count += 1
            elif result == "copy":
                copy_count += 1
            else:
                skip_count += 1
            lbl_dst.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        print(f"  {split}: {len(idxs)} images written")

    # ----- data.yaml
    yaml_text = f"""# Auto-generated by convert_voc_to_yolo.py for '{args.name}'
path: {str(dst).replace(chr(92), '/')}
train: train/images
val: val/images
test: test/images
nc: 1
names:
  - drone
"""
    (dst / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"\n  wrote {dst / 'data.yaml'}")

    # ----- log csv
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["xml", "reason", "clip_count"])
        wr.writeheader()
        wr.writerows(log_rows)
    # also a summary header
    print(f"\n  wrote {log_path}  ({len(log_rows)} skip/error rows)")

    # ----- final summary
    print("\n" + "=" * 70)
    print(f"SUMMARY: {args.name}")
    print(f"  XMLs scanned:    {len(xml_files)}")
    print(f"  Converted:       {len(convertible)}")
    print(f"  Skipped total:   {skipped_no_obj + skipped_no_jpg + skipped_parse_err + skipped_jpg_unreadable}")
    print(f"    no-uav-objects:  {skipped_no_obj}")
    print(f"    no-matching-jpg: {skipped_no_jpg}")
    print(f"    xml-parse-err:   {skipped_parse_err}")
    print(f"    jpg-unreadable:  {skipped_jpg_unreadable}")
    print(f"  Clip events:     {total_clipped}")
    print(f"  Image transfer:  link={link_count}  copy={copy_count}  skip={skip_count}")
    print(f"  Splits:          train={n_tr}  val={n_va}  test={n_te}")
    print("=" * 70)


if __name__ == "__main__":
    main()
