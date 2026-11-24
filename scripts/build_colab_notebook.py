"""
Generator for notebooks/valcnn_multisource_colab.ipynb.

Run locally:  python scripts/build_colab_notebook.py
Produces a Colab notebook that:
  1. checks GPU + mounts Drive,
  2. builds a fast local WORK_ROOT that symlinks the read-only inputs from Drive
     (models, leak-ref crops, kakitamedia anchor) and holds the big derived
     datasets locally (fast writes),
  3. downloads CUB-200-2011 (fast.ai S3 mirror) and FBD-SV-2024 (figshare zip),
     sparse-extracting ONE bird-bearing frame per FBD clip,
  4. runs scripts/valcnn_multisource_suppression.py on GPU with UAV_ROOT set,
  5. prints the gradient table and copies the small outputs back to Drive.

The notebook does NOT touch the experiment methodology — it only prepares paths
and data and sets the UAV_ROOT env var the script already honours.
"""
import json
from pathlib import Path

MD_INTRO = """\
# ValCNN multi-source bird-suppression — Colab runner

Re-runs `scripts/valcnn_multisource_suppression.py` on the Colab GPU over **3 sources**:

| source | adapter | role | license |
|---|---|---|---|
| `kakitamedia` | `coco_list` | Session-12 anchor (kept) | MIT |
| `fbd_sv2024` | `none_all_bird` | small flying birds, surveillance video (NEW) | CC BY 4.0 (figshare 10.6084/m9.figshare.27377595.v1) |
| `cub200` | `cub200` | generic perched-bird worst-case lower bound (NEW) | Caltech CUB-200-2011, non-commercial research |

**Methodology is unchanged.** YOLO @conf0.25/imgsz960 → every detection on a bird image = FP →
10%-pad crop → pHash leak-gate (Hamming≤5) vs {train/drone, train/bird, kakitamedia crops} →
ResNet18 ValCNN score → suppression = frac(score<thr) @0.5 and @0.837 with Wilson CIs.

**Provenance / independence:** both new sources are non-drone lineages (surveillance video; field
ornithology photos) — no WOSDETC/Drone-vs-Bird or anti-drone data. The leak-gate auto-drops any
crop within Hamming 5 of train birds/drones or the kakitamedia crops; the dropped count is the
quantitative proof of independence.

**FBD note:** the dataset ships as 483 video clips with no extracted images. To keep Wilson CIs
valid (25fps frames are near-duplicates, not independent samples), the prep cell extracts **one
bird-bearing frame per clip** (~483 independent images). This is input prep, not a methodology change.

> **Before running:** set `DRIVE_ROOT` in the config cell to where you uploaded the project on Drive,
> and make sure every item in the upload manifest (see `COLAB_RUN_README.md`) is present.
"""

CELL_GPU = """\
# --- 1. GPU + Drive ---
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE  ->  Runtime > Change runtime type > GPU, then rerun")
from google.colab import drive
drive.mount('/content/drive')
"""

CELL_CONFIG = """\
# --- 2. Config: point DRIVE_ROOT at your uploaded project ---
import os
DRIVE_ROOT = "/content/drive/MyDrive/UAV_publication_2026"  # <-- EDIT IF DIFFERENT
WORK_ROOT  = "/content/UAV_Project"                         # fast local root (datasets cached here)
# On Drive the .pt weights live in weights/ ; the script expects them under models/.
# Cell 4 bridges this by symlinking the two needed files weights/<f> -> models/<f>.
WEIGHTS_SUBDIR = "weights"

assert os.path.isdir(DRIVE_ROOT), f"DRIVE_ROOT not found: {DRIVE_ROOT}"
os.environ["UAV_ROOT"] = WORK_ROOT      # the script reads this to override ROOT
print("DRIVE_ROOT =", DRIVE_ROOT)
print("WORK_ROOT  =", WORK_ROOT, "(UAV_ROOT)")
"""

CELL_INSTALL = """\
# --- 3. Deps (Colab ships torch+ultralytics; only ensure imagehash + opencv) ---
try:
    import ultralytics  # noqa
except Exception:
    !pip -q install ultralytics
try:
    import imagehash    # noqa
except Exception:
    !pip -q install imagehash
import cv2  # opencv-python is preinstalled on Colab
print("ultralytics + imagehash + cv2 ready")
"""

CELL_LINKS = """\
# --- 4. Build WORK_ROOT: symlink read-only inputs from Drive, real local dirs for writes ---
import os
DR, WR = DRIVE_ROOT, WORK_ROOT

def link(src_rel, dst_rel=None, required=True):
    \"\"\"Symlink DRIVE/src_rel -> WORK/dst_rel (dst defaults to src).\"\"\"
    dst_rel = dst_rel or src_rel
    src, dst = os.path.join(DR, src_rel), os.path.join(WR, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        print("  exists:", dst_rel); return
    if not os.path.exists(src):
        m = f"  MISSING on Drive: {src_rel}"
        if required: raise FileNotFoundError(m + "   <-- upload it (see COLAB_RUN_README.md)")
        print(m, "(optional)"); return
    os.symlink(src, dst); print(f"  linked: {src_rel} -> {dst_rel}")

# --- weights: Drive keeps them in weights/, the script wants them in models/ ---
# Bridge ONLY the two needed files. The ResNet18 ValCNN is the model of record;
# the old weights/valcnn_mobilenetv3.pth is deliberately NOT linked so it can't load.
print("Bridging weights/ -> models/:")
link(f"{WEIGHTS_SUBDIR}/valcnn_resnet18_best.pt",        "models/valcnn_resnet18_best.pt")
link(f"{WEIGHTS_SUBDIR}/yolo11s_combined_960_seed42_best.pt", "models/yolo11s_combined_960_seed42_best.pt")

# read-only inputs (resolved through Drive FUSE; reads are fine)
REQUIRED = [
    "scripts/valcnn_multisource_suppression.py",
    "datasets/valcnn/train/drone",                       # leak ref
    "datasets/valcnn/train/bird",                        # leak ref
    "datasets/valcnn/crossdomain_neg_raw",               # leak ref = kakitamedia crops
    "datasets/crossdomain_bird_test/images",             # kakitamedia anchor SOURCE images
    "datasets/crossdomain_bird_test/annotations/train.json",
]
print("Linking required inputs:")
for rel in REQUIRED:
    link(rel, required=True)

# guard: confirm the ResNet18 model of record is the one that will load
import os as _os
_m = _os.path.join(WR, "models/valcnn_resnet18_best.pt")
assert _os.path.exists(_m), "valcnn_resnet18_best.pt did not resolve -> upload it to Drive weights/"
assert _os.path.getsize(_m) > 1_000_000, "valcnn_resnet18_best.pt looks too small/corrupt"
print("OK: ValCNN = ResNet18 (valcnn_resnet18_best.pt); mobilenetv3 ignored.")

# local (fast) dirs for everything the script WRITES + the two new datasets
for rel in ["outputs",
            "datasets/valcnn/multisource_neg_raw",
            "datasets/crossdomain_birds"]:
    os.makedirs(os.path.join(WR, rel), exist_ok=True)
print("WORK_ROOT ready.")
"""

CELL_CUB = """\
# --- 5. Download CUB-200-2011 (fast.ai S3 mirror) -> datasets/crossdomain_birds/CUB_200_2011 ---
import os, tarfile
cb_root = os.path.join(WORK_ROOT, "datasets/crossdomain_birds")
cub_dir = os.path.join(cb_root, "CUB_200_2011")
if os.path.exists(os.path.join(cub_dir, "images.txt")) and os.path.isdir(os.path.join(cub_dir, "images")):
    print("CUB already present:", cub_dir)
else:
    tgz = "/content/CUB_200_2011.tgz"
    if not os.path.exists(tgz):
        # official (often down): http://www.vision.caltech.edu/visipedia-data/CUB-200-2011/CUB_200_2011.tgz
        !wget -q --show-progress -O {tgz} https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz
    print("extracting CUB ...")
    with tarfile.open(tgz) as t:
        t.extractall(cb_root)        # creates CUB_200_2011/{images, images.txt, bounding_boxes.txt, ...}
    print("CUB extracted ->", cub_dir)
!ls {cub_dir} | head
"""

CELL_FBD = """\
# --- 6. Download FBD-SV-2024 (figshare zip) + sparse-extract ONE bird frame per clip ---
import os, glob, re, xml.etree.ElementTree as ET
from collections import defaultdict
import cv2

fbd_out = os.path.join(WORK_ROOT, "datasets/crossdomain_birds/fbd_sv2024/images")
os.makedirs(fbd_out, exist_ok=True)

if glob.glob(os.path.join(fbd_out, "*.jpg")):
    print("FBD frames already present:", len(glob.glob(os.path.join(fbd_out, "*.jpg"))))
else:
    zip_path = "/content/FBD-SV-2024.zip"
    if not os.path.exists(zip_path):
        # figshare DOI 10.6084/m9.figshare.27377595.v1  (CC BY 4.0, 1.79 GB)
        !wget -q --show-progress -O {zip_path} https://ndownloader.figshare.com/files/50113731
    if not glob.glob("/content/**/labels", recursive=True):
        print("unzipping ...")
        !cd /content && unzip -q -o FBD-SV-2024.zip

    # locate dataset base = the dir that contains both 'labels' and 'videos'
    base = None
    for lab in glob.glob("/content/**/labels", recursive=True):
        b = os.path.dirname(lab)
        if os.path.isdir(os.path.join(b, "videos")):
            base = b; break
    assert base, "could not locate FBD-SV-2024 base (need sibling 'labels' and 'videos' dirs)"
    print("FBD base:", base)

    # group bird-bearing frames per (split, clip) from the VOC-XML labels
    byvid = defaultdict(list)
    for x in glob.glob(os.path.join(base, "labels", "*", "*.xml")):
        split = os.path.basename(os.path.dirname(x))
        m = re.match(r"(.+)_(\\d+)$", os.path.basename(x)[:-4])
        if not m:
            continue
        vid, fr = m.group(1), int(m.group(2))
        try:
            root = ET.parse(x).getroot()
            has_bird = any((o.findtext("name") or "").strip().lower() == "bird"
                           for o in root.findall("object"))
        except Exception:
            has_bird = False
        if has_bird:
            byvid[(split, vid)].append(fr)

    saved = failed = 0
    for (split, vid), frames in sorted(byvid.items()):
        frames.sort()
        fr = frames[len(frames) // 2]              # median bird frame = 1 independent sample/clip
        mp4 = os.path.join(base, "videos", split, vid + ".mp4")
        if not os.path.exists(mp4):
            failed += 1; continue
        cap = cv2.VideoCapture(mp4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read(); cap.release()
        if not ok or img is None:
            failed += 1; continue
        cv2.imwrite(os.path.join(fbd_out, f"{split}_{vid}_f{fr:06d}.jpg"), img)
        saved += 1
    print(f"FBD: {saved} independent frames saved ({len(byvid)} clips, {failed} failed)")
!ls {fbd_out} | head
"""

CELL_PREFLIGHT = """\
# --- 7. Preflight: confirm every path the script needs resolves ---
import os, glob
def count(rel):
    p = os.path.join(WORK_ROOT, rel)
    if not os.path.exists(p): return "MISSING"
    if os.path.isdir(p): return f"{len(glob.glob(os.path.join(p, '**', '*'), recursive=True))} entries"
    return "file"
for rel in [
    "scripts/valcnn_multisource_suppression.py",
    "models/valcnn_resnet18_best.pt",
    "models/yolo11s_combined_960_seed42_best.pt",
    "datasets/valcnn/train/drone",
    "datasets/valcnn/train/bird",
    "datasets/valcnn/crossdomain_neg_raw",
    "datasets/crossdomain_bird_test/images",
    "datasets/crossdomain_birds/fbd_sv2024/images",
    "datasets/crossdomain_birds/CUB_200_2011/images",
]:
    print(f"{rel:55s} {count(rel)}")
"""

CELL_RUN = """\
# --- 8. Run the experiment on GPU (methodology untouched) ---
import os
os.environ["UAV_ROOT"] = WORK_ROOT
!cd {WORK_ROOT} && UAV_ROOT={WORK_ROOT} python scripts/valcnn_multisource_suppression.py
"""

CELL_OUT = """\
# --- 9. Show the gradient table + copy small outputs back to Drive (persistent) ---
import os, shutil
tbl = os.path.join(WORK_ROOT, "outputs", "valcnn_multisource_table.csv")
print("==== per-source summary table ====")
print(open(tbl).read())

dst = os.path.join(DRIVE_ROOT, "outputs"); os.makedirs(dst, exist_ok=True)
for f in ["valcnn_multisource_table.csv",
          "valcnn_multisource_suppression.csv",
          "valcnn_multisource_suppression.json"]:
    src = os.path.join(WORK_ROOT, "outputs", f)
    if os.path.exists(src):
        shutil.copy(src, dst)
print("copied outputs ->", dst)
print("\\nGradient table printed above (cell 8).")
"""


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


nb = {
    "cells": [
        md(MD_INTRO), code(CELL_GPU), code(CELL_CONFIG), code(CELL_INSTALL),
        code(CELL_LINKS), code(CELL_CUB), code(CELL_FBD), code(CELL_PREFLIGHT),
        code(CELL_RUN), code(CELL_OUT),
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "name": "valcnn_multisource_colab.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 0,
}

out = Path(__file__).resolve().parent.parent / "notebooks" / "valcnn_multisource_colab.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
