"""
STEP 1 — Dataset Inspector (updated paths)
Usage: python step1_inspect.py
"""

import os
import json
import glob

BASE = os.path.join(os.path.expanduser("~"), "Desktop", "UAV_PROJECT", "datasets", "raw")

ROOT_FOLDERS = [
    os.path.join(BASE, "mendeley",         "archive (5)", "BirdVsDrone"),
    os.path.join(BASE, "dut_anti_uav",     "archive (4)", "dataset"),
    os.path.join(BASE, "kaggle_bird_drone","Dataset"),
    os.path.join(BASE, "drone_vs_bird",    "Dataset"),
]

NAMES = ["Mendeley", "DUT_Anti_UAV", "Kaggle_Bird_Drone", "Drone_vs_Bird"]

def count_files(folder, ext):
    return len(glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True))

def detect_format(folder):
    has_txt  = count_files(folder, "txt") > 0
    has_xml  = count_files(folder, "xml") > 0
    has_json = count_files(folder, "json") > 0
    fmt = []

    if has_txt:
        txts = glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)
        yolo_count = 0
        for t in txts[:20]:
            try:
                with open(t, "r", errors="ignore") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            [float(x) for x in parts]
                            yolo_count += 1
                            break
            except:
                pass
        fmt.append("YOLO .txt" if yolo_count > 0 else ".txt (labels/README only)")

    if has_xml:
        xmls = glob.glob(os.path.join(folder, "**", "*.xml"), recursive=True)
        if xmls:
            try:
                with open(xmls[0], "r", errors="ignore") as f:
                    content = f.read()
                fmt.append("Pascal VOC XML" if "<annotation>" in content else "XML (unknown)")
            except:
                pass

    if has_json:
        jsons = [j for j in glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)
                 if "roboflow" not in j.lower()]
        if jsons:
            try:
                with open(jsons[0], "r") as f:
                    data = json.load(f)
                fmt.append("COCO JSON" if "annotations" in data else "JSON (other)")
            except:
                fmt.append("JSON (unreadable)")

    images = (count_files(folder, "jpg") +
              count_files(folder, "jpeg") +
              count_files(folder, "png"))

    return fmt if fmt else ["No annotations found"], images

print("\n" + "="*65)
print("  UAV PROJECT — DATASET INSPECTION REPORT")
print("="*65)

total_images = 0

for i, folder in enumerate(ROOT_FOLDERS):
    name = NAMES[i]
    print(f"\n[{name}]")
    print(f"  Path: {folder}")

    if not os.path.exists(folder):
        print(f"  STATUS : NOT FOUND")
        print(f"  -> Check the path in VS Code explorer matches above.")
        continue

    contents = os.listdir(folder)
    if not contents:
        print(f"  STATUS : EMPTY")
        continue

    formats, images = detect_format(folder)
    total_images += images

    txt  = count_files(folder, "txt")
    xml  = count_files(folder, "xml")
    jsn  = count_files(folder, "json")

    print(f"  STATUS : FOUND")
    print(f"  Images : {images}")
    print(f"  Format : {', '.join(formats)}")
    print(f"  .txt   : {txt}  |  .xml: {xml}  |  .json: {jsn}")

    yamls = glob.glob(os.path.join(folder, "**", "data.yaml"), recursive=True)
    if yamls:
        print(f"  data.yaml: FOUND")
        with open(yamls[0]) as f:
            for line in f:
                if "names" in line or "nc" in line:
                    print(f"    {line.strip()}")

    subdirs = [d for d in os.listdir(folder)
               if os.path.isdir(os.path.join(folder, d))]
    print(f"  Subfolders: {subdirs}")

print("\n" + "="*65)
print(f"  TOTAL IMAGES: {total_images}")
print("="*65)
print("\nNext: run step2_merge.py\n")