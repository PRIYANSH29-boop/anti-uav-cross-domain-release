"""
run_multisource_colab.py  —  one-cell Colab GPU runner for the ValCNN
multi-source bird-suppression test.

WHAT IT DOES (single self-contained script; paste into ONE Colab GPU cell):
  1. pip install ultralytics imagehash      (torch/torchvision preinstalled on Colab)
  2. mount Drive, locate uav_birdrun_bundle.zip, unzip -> WORK=/content/uav_run
     (bundle provides: models/{valcnn_resnet18_best.pt, yolo11s_combined_960_seed42_best.pt},
      datasets/valcnn/train/{drone,bird}, datasets/valcnn/crossdomain_neg_raw,
      scripts/valcnn_multisource_suppression.py)
  3. download the 2 NEW bird sources into WORK/datasets/crossdomain_birds/ :
       - CUB-200-2011 (fast.ai S3 mirror; ships images.txt + bounding_boxes.txt)
       - FBD-SV-2024  (figshare zip; sparse-extract 1 bird-bearing frame per clip,
                       so 25fps near-duplicate frames don't violate the Wilson-CI
                       independence assumption — input prep only, methodology intact)
  4. guard: assert WORK/models/valcnn_resnet18_best.pt loads as a ResNet18 (NOT the
     old MobileNetV3), then run WORK/scripts/valcnn_multisource_suppression.py with
     UAV_ROOT=WORK.  The kakitamedia anchor auto-skips (its source images aren't in
     the bundle); crossdomain_neg_raw is still used as a leak reference.
  5. print the gradient table and copy WORK/outputs/ back to Drive.

Uses ONLY the weights inside the bundle (WORK/models/). Drive's weights/ folder is
never read.
"""
import os
import re
import glob
import sys
import shutil
import zipfile
import tarfile
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict

# ----------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------
WORK = "/content/uav_run"
BUNDLE_NAME = "uav_birdrun_bundle.zip"
DRIVE_MOUNT = "/content/drive"
# where outputs are copied back on Drive (sits next to the bundle's folder)
DRIVE_OUT_SUBDIR = "MyDrive/UAV_publication_2026/outputs"

CUB_URL = "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz"
FBD_URL = "https://ndownloader.figshare.com/files/50113731"  # figshare 10.6084/m9.figshare.27377595.v1 (CC BY 4.0)


def sh(cmd):
    print("  $", cmd)
    subprocess.run(cmd, shell=True, check=True)


# ----------------------------------------------------------------------------
# 1. deps
# ----------------------------------------------------------------------------
print("[1/5] installing ultralytics + imagehash ...")
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "ultralytics", "imagehash"], check=True)
import cv2  # noqa: E402  (opencv-python ships with Colab)

# ----------------------------------------------------------------------------
# 2. mount Drive, find + unzip the bundle
# ----------------------------------------------------------------------------
print("[2/5] mounting Drive + unzipping bundle ...")
from google.colab import drive  # noqa: E402
drive.mount(DRIVE_MOUNT)

matches = glob.glob(f"{DRIVE_MOUNT}/MyDrive/**/{BUNDLE_NAME}", recursive=True)
if not matches:
    raise FileNotFoundError(
        f"{BUNDLE_NAME} not found anywhere under {DRIVE_MOUNT}/MyDrive. "
        f"Upload it to your Drive (see the 'where to put it' note).")
bundle = matches[0]
print("  found bundle:", bundle)

if os.path.exists(WORK):
    shutil.rmtree(WORK)
os.makedirs(WORK, exist_ok=True)
with zipfile.ZipFile(bundle) as z:
    z.extractall(WORK)

# tolerate a bundle that unzips into a single top-level subfolder
if not os.path.isdir(os.path.join(WORK, "models")):
    subs = [d for d in glob.glob(os.path.join(WORK, "*")) if os.path.isdir(d)]
    if len(subs) == 1 and os.path.isdir(os.path.join(subs[0], "models")):
        inner = subs[0]
        for name in os.listdir(inner):
            shutil.move(os.path.join(inner, name), os.path.join(WORK, name))
        os.rmdir(inner)
print("  WORK contents:", sorted(os.listdir(WORK)))

# sanity: the bundle pieces the script needs
for rel in ["models/valcnn_resnet18_best.pt",
            "models/yolo11s_combined_960_seed42_best.pt",
            "datasets/valcnn/train/drone",
            "datasets/valcnn/train/bird",
            "datasets/valcnn/crossdomain_neg_raw",
            "scripts/valcnn_multisource_suppression.py"]:
    p = os.path.join(WORK, rel)
    if not os.path.exists(p):
        raise FileNotFoundError(f"bundle missing expected item: {rel}")
print("  bundle layout OK")

# ----------------------------------------------------------------------------
# 3. download the two NEW bird sources
# ----------------------------------------------------------------------------
print("[3/5] preparing new bird sources (CUB-200-2011 + FBD-SV-2024) ...")
CB_ROOT = os.path.join(WORK, "datasets", "crossdomain_birds")
os.makedirs(CB_ROOT, exist_ok=True)

# --- CUB-200-2011 (fast.ai S3 mirror) ---
cub_dir = os.path.join(CB_ROOT, "CUB_200_2011")
if os.path.exists(os.path.join(cub_dir, "images.txt")) and os.path.isdir(os.path.join(cub_dir, "images")):
    print("  CUB already present:", cub_dir)
else:
    tgz = "/content/CUB_200_2011.tgz"
    if not os.path.exists(tgz):
        sh(f"wget -q --show-progress -O {tgz} {CUB_URL}")
    print("  extracting CUB ...")
    with tarfile.open(tgz) as t:
        t.extractall(CB_ROOT)  # -> CUB_200_2011/{images, images.txt, bounding_boxes.txt, ...}
    print("  CUB ready:", cub_dir)

# --- FBD-SV-2024 (figshare zip) -> 1 bird-bearing frame per clip ---
fbd_out = os.path.join(CB_ROOT, "fbd_sv2024", "images")
os.makedirs(fbd_out, exist_ok=True)
if glob.glob(os.path.join(fbd_out, "*.jpg")):
    print("  FBD frames already present:", len(glob.glob(os.path.join(fbd_out, "*.jpg"))))
else:
    zpath = "/content/FBD-SV-2024.zip"
    if not os.path.exists(zpath):
        sh(f"wget -q --show-progress -O {zpath} {FBD_URL}")
    if not glob.glob("/content/**/labels", recursive=True):
        print("  unzipping FBD ...")
        sh("cd /content && unzip -q -o FBD-SV-2024.zip")

    # base dir = the one holding sibling 'labels' and 'videos'
    base = None
    for lab in glob.glob("/content/**/labels", recursive=True):
        b = os.path.dirname(lab)
        if os.path.isdir(os.path.join(b, "videos")):
            base = b
            break
    if not base:
        raise RuntimeError("could not locate FBD-SV-2024 base (need sibling 'labels' and 'videos')")
    print("  FBD base:", base)

    byvid = defaultdict(list)
    for x in glob.glob(os.path.join(base, "labels", "*", "*.xml")):
        split = os.path.basename(os.path.dirname(x))
        m = re.match(r"(.+)_(\d+)$", os.path.basename(x)[:-4])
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
        fr = frames[len(frames) // 2]  # median bird frame = 1 independent sample / clip
        mp4 = os.path.join(base, "videos", split, vid + ".mp4")
        if not os.path.exists(mp4):
            failed += 1
            continue
        cap = cv2.VideoCapture(mp4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        cap.release()
        if not ok or img is None:
            failed += 1
            continue
        cv2.imwrite(os.path.join(fbd_out, f"{split}_{vid}_f{fr:06d}.jpg"), img)
        saved += 1
    print(f"  FBD: {saved} independent frames ({len(byvid)} clips, {failed} failed)")

# ----------------------------------------------------------------------------
# 4. guard (ResNet18, NOT MobileNetV3) + run the experiment on GPU
# ----------------------------------------------------------------------------
print("[4/5] guard: confirm ValCNN weights load as ResNet18 ...")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torchvision import models  # noqa: E402

VALCNN_PT = os.path.join(WORK, "models", "valcnn_resnet18_best.pt")
assert os.path.getsize(VALCNN_PT) > 1_000_000, "valcnn_resnet18_best.pt too small/corrupt"
_ck = torch.load(VALCNN_PT, map_location="cpu", weights_only=False)
_sd = _ck.get("model_state", _ck.get("state_dict", _ck)) if isinstance(_ck, dict) else _ck
_m = models.resnet18(weights=None)
_m.fc = nn.Linear(_m.fc.in_features, 1)
# strict load proves these weights ARE a ResNet18 head=1 (MobileNetV3 would raise here)
_m.load_state_dict(_sd)
assert any(k.startswith("layer4") for k in _sd), "state_dict lacks ResNet layer4 — not a ResNet18!"
print("  OK: weights load strictly into ResNet18 (mobilenetv3 ruled out).")
print("  GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (set Runtime->GPU)")
del _m, _ck, _sd

print("[4/5] running multisource suppression on GPU (methodology untouched) ...")
env = dict(os.environ, UAV_ROOT=WORK)
script = os.path.join(WORK, "scripts", "valcnn_multisource_suppression.py")
subprocess.run([sys.executable, script], cwd=WORK, env=env, check=True)

# ----------------------------------------------------------------------------
# 5. show the gradient table + copy outputs back to Drive
# ----------------------------------------------------------------------------
print("[5/5] results ...")
tbl = os.path.join(WORK, "outputs", "valcnn_multisource_table.csv")
if os.path.exists(tbl):
    print("\n==== per-source gradient table (valcnn_multisource_table.csv) ====")
    with open(tbl) as f:
        print(f.read())

dst = os.path.join(DRIVE_MOUNT, DRIVE_OUT_SUBDIR)
os.makedirs(dst, exist_ok=True)
for f in ["valcnn_multisource_table.csv",
          "valcnn_multisource_suppression.csv",
          "valcnn_multisource_suppression.json"]:
    src = os.path.join(WORK, "outputs", f)
    if os.path.exists(src):
        shutil.copy(src, dst)
print("copied outputs ->", dst)
print("\nDONE. The gradient table is printed above.")
