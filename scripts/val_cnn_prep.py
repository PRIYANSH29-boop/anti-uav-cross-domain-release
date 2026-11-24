import os
import shutil
import random
import glob
from pathlib import Path
from tqdm import tqdm

BASE = os.path.join(os.path.expanduser("~"), "Desktop", "Drone_Detection", "UAV_Project")
CNN_TRAIN   = os.path.join(BASE, "cnn", "train")
BIRD_SOURCE = os.path.join(BASE, "datasets", "final_merged_4111", "images", "train")
BIRD_LABELS = os.path.join(BASE, "datasets", "final_merged_4111", "labels", "train")
OUTPUT_DIR  = os.path.join(BASE, "datasets", "val_cnn_dataset")

MAX_PER_CLASS = 1500
TRAIN_RATIO   = 0.80
RANDOM_SEED   = 42

def find_images(folder):
    imgs = []
    for ext in ["jpg","jpeg","png","JPG","JPEG","PNG"]:
        imgs += glob.glob(os.path.join(folder,"**",f"*.{ext}"), recursive=True)
    return list(set(imgs))

def copy_split(images, class_name, max_count):
    random.shuffle(images)
    selected   = images[:max_count]
    n_train    = int(len(selected) * TRAIN_RATIO)
    train_imgs = selected[:n_train]
    val_imgs   = selected[n_train:]

    train_dir = os.path.join(OUTPUT_DIR, "train", class_name)
    val_dir   = os.path.join(OUTPUT_DIR, "val",   class_name)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir,   exist_ok=True)

    for i, img in enumerate(tqdm(train_imgs, desc=f"  {class_name} train")):
        ext = Path(img).suffix.lower() or ".jpg"
        shutil.copy2(img, os.path.join(train_dir, f"{class_name}_{i:05d}{ext}"))

    for i, img in enumerate(tqdm(val_imgs, desc=f"  {class_name} val")):
        ext = Path(img).suffix.lower() or ".jpg"
        shutil.copy2(img, os.path.join(val_dir, f"{class_name}_{i:05d}{ext}"))

    return len(train_imgs), len(val_imgs)

def main():
    print("\n" + "="*60)
    print("  VALIDATION CNN DATASET PREPARATION")
    print("  Binary: drone vs not_drone")
    print("="*60)

    random.seed(RANDOM_SEED)

    print(f"\nChecking paths:")
    print(f"  CNN train  : {CNN_TRAIN}")
    print(f"  Exists     : {os.path.exists(CNN_TRAIN)}")
    print(f"  Bird source: {BIRD_SOURCE}")
    print(f"  Exists     : {os.path.exists(BIRD_SOURCE)}")

    if not os.path.exists(CNN_TRAIN):
        print("\n[ERROR] CNN train folder not found.")
        print(f"Expected: {CNN_TRAIN}")
        return

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = {}

    print(f"\n[1/2] Collecting DRONE images...")
    subfolders = [d for d in os.listdir(CNN_TRAIN)
                  if os.path.isdir(os.path.join(CNN_TRAIN, d))]
    print(f"  Subfolders: {subfolders}")

    drone_imgs = find_images(CNN_TRAIN)
    print(f"  Total images: {len(drone_imgs)}")

    if not drone_imgs:
        print("  [ERROR] No images found.")
        return

    tr, vl = copy_split(drone_imgs, "drone", MAX_PER_CLASS)
    results["drone"] = (tr, vl)

    print(f"\n[2/2] Collecting NOT_DRONE images (birds)...")
    bird_imgs = []

    if os.path.exists(BIRD_SOURCE) and os.path.exists(BIRD_LABELS):
        all_imgs = find_images(BIRD_SOURCE)
        print(f"  Images in final_merged train: {len(all_imgs)}")

        for img in all_imgs:
            lbl = os.path.join(BIRD_LABELS, Path(img).stem + ".txt")
            if os.path.exists(lbl):
                with open(lbl, errors="ignore") as f:
                    classes = [int(l.split()[0]) for l in f
                               if l.strip() and len(l.split()) == 5]
                if classes and all(c == 1 for c in classes):
                    bird_imgs.append(img)

        print(f"  Bird-only images found: {len(bird_imgs)}")

    if not bird_imgs:
        print("  Falling back to all final_merged images...")
        if os.path.exists(BIRD_SOURCE):
            bird_imgs = find_images(BIRD_SOURCE)
            print(f"  Found: {len(bird_imgs)} images")
        else:
            print(f"  [ERROR] Bird source not found: {BIRD_SOURCE}")
            return

    tr, vl = copy_split(bird_imgs, "not_drone", MAX_PER_CLASS)
    results["not_drone"] = (tr, vl)

    print("\n" + "="*60)
    print("  DATASET READY")
    print("="*60)
    total_train = 0
    total_val   = 0
    for cls, (tr, vl) in results.items():
        bar = "x" * int(tr / 60)
        print(f"  {cls:12s}: train={tr}  val={vl}  {bar}")
        total_train += tr
        total_val   += vl
    print(f"\n  Total train : {total_train}")
    print(f"  Total val   : {total_val}")
    print(f"  Output      : {OUTPUT_DIR}")
    print(f"\n  Next steps:")
    print(f"  1. Zip val_cnn_dataset folder")
    print(f"  2. Upload to Google Drive")
    print(f"  3. Run val_cnn_colab.ipynb on Colab")
    print("="*60)

if __name__ == "__main__":
    main()
    