"""
Apply the Session-11 dedup methodology to Session 9's original 4,087 detection
pool, ablation-style. Same algorithm as scripts/dedup_and_split.py but for the
S9 layout (images/{train,val,test}/) and single-class collapse.

Pipeline:
  1. Hash every image (multiprocessing).
  2. For each image, inspect its label file:
       - If at least one class-0 (drone) annotation -> keep image; strip class-1 lines.
       - If only class-1 (bird) annotations         -> drop image.
       - If empty / missing                         -> drop image.
  3. Union-find clustering on retained images, hamming <= 5.
  4. Cluster cap N=5 (deterministic random sample with seed).
  5. Split clusters 70/20/10 with seed=42 (whole clusters -> one split).
  6. Hardlink images, write single-class labels.
  7. Verify cross-split residual hits == 0.
  8. Write data.yaml + log CSV.

Output:
  datasets/final_4087_deduped_yolo/{train,val,test}/{images,labels}/  + data.yaml
  _audit_archive/session11_pretrain/_session9_dedup_log.csv
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
S9_ROOT = PROJECT_ROOT / "_archive_pre_session10" / "datasets" / "final_merged_4111"
S9_IMG_BASE = S9_ROOT / "images"
S9_LBL_BASE = S9_ROOT / "labels"

OUT_ROOT = PROJECT_ROOT / "datasets" / "final_4087_deduped_yolo"
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
LOG = AUDIT_DIR / "_session9_dedup_log.csv"

HAM_THRESHOLD = 5
CLUSTER_CAP = 5
SEED = 42
RATIOS = (0.70, 0.20, 0.10)
SOURCE_SPLITS = ("train", "val", "test")
DRONE_CLASS = 0
BIRD_CLASS = 1


def hash_one(args):
    src_split, p_str = args
    p = Path(p_str)
    try:
        with Image.open(p) as im:
            h = imagehash.phash(im)
        return (src_split, p.name, int(str(h), 16), None)
    except Exception as e:
        return (src_split, p.name, None, str(e))


def parse_label(lbl_path: Path):
    """Return (drone_lines, bird_lines, other_lines). Each line is the raw text line.

    If the label file is missing or empty, all three are empty lists.
    """
    if not lbl_path.exists():
        return [], [], []
    drones, birds, others = [], [], []
    try:
        text = lbl_path.read_text(encoding="utf-8")
    except Exception:
        return [], [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            cls = int(parts[0])
        except (ValueError, IndexError):
            others.append(line)
            continue
        if cls == DRONE_CLASS:
            drones.append(line)
        elif cls == BIRD_CLASS:
            birds.append(line)
        else:
            others.append(line)
    return drones, birds, others


def popcount_u64(x_arr):
    x = x_arr - ((x_arr >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)


def build_clusters(records, threshold=HAM_THRESHOLD):
    n = len(records)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    hashes = np.array([r[2] for r in records], dtype=np.uint64)
    has_bc = hasattr(np, "bitwise_count")
    for i in range(n - 1):
        x = np.bitwise_xor(hashes[i], hashes[i + 1:])
        ham = np.bitwise_count(x).astype(np.int32) if has_bc else popcount_u64(x)
        close = np.where(ham <= threshold)[0]
        for off in close:
            union(i, int(off) + i + 1)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    return list(comps.values())


def pick_kept(component, records, cap=CLUSTER_CAP, seed=SEED):
    members = [records[i] for i in component]
    members.sort(key=lambda r: (r[0], r[1]))
    canonical = members[0]
    if len(members) <= cap:
        return canonical, members
    rest = members[1:]
    rng = random.Random(seed ^ hash((canonical[0], canonical[1])))
    sampled = rng.sample(rest, cap - 1)
    return canonical, [canonical] + sampled


def assign_splits_by_cluster(cluster_kept, ratios=RATIOS, seed=SEED):
    rng = random.Random(seed)
    idxs = list(range(len(cluster_kept)))
    rng.shuffle(idxs)
    n = len(idxs)
    n_train_c = int(round(n * ratios[0]))
    n_val_c   = int(round(n * ratios[1]))
    return {
        "train": [r for k in idxs[:n_train_c]               for r in cluster_kept[k]],
        "val":   [r for k in idxs[n_train_c:n_train_c+n_val_c] for r in cluster_kept[k]],
        "test":  [r for k in idxs[n_train_c+n_val_c:]       for r in cluster_kept[k]],
    }, (n_train_c, n_val_c, n - n_train_c - n_val_c)


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return "skip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def verify_cross_split_zero(by_split, threshold=HAM_THRESHOLD):
    def vec_pairs(la, lb):
        if not la or not lb:
            return 0
        ha = np.array([r[2] for r in la], dtype=np.uint64)
        hb = np.array([r[2] for r in lb], dtype=np.uint64)
        has_bc = hasattr(np, "bitwise_count")
        count = 0
        for i in range(len(ha)):
            x = np.bitwise_xor(ha[i], hb)
            ham = np.bitwise_count(x).astype(np.int32) if has_bc else popcount_u64(x)
            count += int((ham <= threshold).sum())
        return count
    return {
        "train_x_val":  vec_pairs(by_split["train"], by_split["val"]),
        "train_x_test": vec_pairs(by_split["train"], by_split["test"]),
        "val_x_test":   vec_pairs(by_split["val"],   by_split["test"]),
    }


def main():
    print("=" * 70, flush=True)
    print("S9 DEDUP ABLATION  (apply S11 methodology to the original 4,087 pool)", flush=True)
    print("=" * 70, flush=True)

    # ---- enumerate ----
    jobs = []
    for split in SOURCE_SPLITS:
        d = S9_IMG_BASE / split
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                jobs.append((split, str(p)))
    print(f"\n  S9 images enumerated: {len(jobs)}", flush=True)
    src_split_counts = Counter(j[0] for j in jobs)
    print(f"  source-split distribution: {dict(src_split_counts)}", flush=True)

    # ---- hash (multiprocessing) ----
    print(f"\n[hash] using {max(1, mp.cpu_count() // 2)} workers", flush=True)
    workers = max(1, mp.cpu_count() // 2)
    t0 = time.time()
    hash_recs = []  # (src_split, file, hash_int)
    fails = 0
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(hash_one, jobs, chunksize=50), 1):
            split, fname, h, err = r
            if err is None:
                hash_recs.append((split, fname, h))
            else:
                fails += 1
            if i % 1000 == 0 or i == len(jobs):
                rate = i / (time.time() - t0 + 1e-6)
                print(f"  [{i}/{len(jobs)}]  ({rate:.0f} img/s, {time.time()-t0:.1f}s)", flush=True)
    print(f"  done.  successes={len(hash_recs)}  failures={fails}", flush=True)

    # ---- single-class filter ----
    print(f"\n[class-filter] dropping bird-only images, stripping class-1 lines from mixed...", flush=True)
    kept_recs = []  # (src_split, file, hash_int)  -- only images with at least 1 drone
    dropped_no_drone = 0
    n_with_birds_stripped = 0  # images that had bird annotations stripped (still kept)
    n_drone_anns_kept = 0
    n_bird_anns_dropped = 0
    label_lines_for_image = {}  # (src_split, file) -> [drone_lines]

    for src_split, fname, h in hash_recs:
        stem = Path(fname).stem
        lbl = S9_LBL_BASE / src_split / f"{stem}.txt"
        drones, birds, _ = parse_label(lbl)
        if not drones:
            dropped_no_drone += 1
            continue
        n_drone_anns_kept += len(drones)
        if birds:
            n_with_birds_stripped += 1
            n_bird_anns_dropped += len(birds)
        kept_recs.append((src_split, fname, h))
        label_lines_for_image[(src_split, fname)] = drones

    print(f"  dropped bird-only / empty:           {dropped_no_drone}", flush=True)
    print(f"  kept (have at least one drone):       {len(kept_recs)}", flush=True)
    print(f"  images with bird lines stripped:     {n_with_birds_stripped}", flush=True)
    print(f"  drone annotations preserved:         {n_drone_anns_kept}", flush=True)
    print(f"  bird annotations dropped:            {n_bird_anns_dropped}", flush=True)

    # ---- union-find clustering ----
    print(f"\n[cluster] union-find on retained {len(kept_recs)} images (hamming <= {HAM_THRESHOLD})", flush=True)
    t0 = time.time()
    comps = build_clusters(kept_recs)
    n_clusters = len(comps)
    cluster_sizes = Counter(len(c) for c in comps)
    print(f"  clusters: {n_clusters}  (singletons: {cluster_sizes.get(1, 0)})  ({time.time()-t0:.1f}s)", flush=True)
    print(f"  size distribution (top 10): {dict(sorted(cluster_sizes.items())[:10])}", flush=True)
    largest = max(len(c) for c in comps)
    print(f"  largest cluster: {largest} members", flush=True)

    # ---- cap N=5 ----
    print(f"\n[cap] N={CLUSTER_CAP} per cluster (random sample if larger)", flush=True)
    cluster_data = []  # (canonical, all_members, kept_members)
    cluster_kept = []
    for comp in comps:
        all_members = [kept_recs[i] for i in comp]
        all_members.sort(key=lambda r: (r[0], r[1]))
        canonical, kept = pick_kept(comp, kept_recs)
        cluster_data.append((canonical, all_members, kept))
        cluster_kept.append(kept)
    total_kept = sum(len(k) for k in cluster_kept)
    print(f"  kept after cap: {total_kept} of {len(kept_recs)} drone-bearing images", flush=True)

    # ---- split on clusters, seed=42, 70/20/10 ----
    by_split, (cl_tr, cl_va, cl_te) = assign_splits_by_cluster(cluster_kept)
    n_tr, n_va, n_te = len(by_split["train"]), len(by_split["val"]), len(by_split["test"])
    print(f"\n[split] clusters: train={cl_tr} val={cl_va} test={cl_te}", flush=True)
    print(f"        images:   train={n_tr}  val={n_va}  test={n_te}", flush=True)

    # ---- write new tree ----
    if OUT_ROOT.exists():
        print(f"\n  removing existing {OUT_ROOT}", flush=True)
        shutil.rmtree(OUT_ROOT)
    for split in ("train", "val", "test"):
        (OUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    # NOTE: 338 of 3,595 unique filenames collide across source splits in S9
    # (per-split-restarted numbering: e.g. dvb_avionicsdata_000000.jpg exists in
    # all three of train/val/test as DIFFERENT images). Prefix output filenames
    # with source split to make them globally unique.
    link_count = 0
    copy_count = 0
    skip_count = 0
    for split, recs in by_split.items():
        for rec in recs:
            src_split, fname, _ = rec
            src_img = S9_IMG_BASE / src_split / fname
            new_fname = f"{src_split}__{fname}"
            dst_img = OUT_ROOT / split / "images" / new_fname
            r = link_or_copy(src_img, dst_img)
            if r == "link":
                link_count += 1
            elif r == "copy":
                copy_count += 1
            else:
                skip_count += 1
            # write single-class label (use prefixed stem to match image)
            drone_lines = label_lines_for_image[(src_split, fname)]
            dst_lbl = OUT_ROOT / split / "labels" / (Path(new_fname).stem + ".txt")
            dst_lbl.write_text("\n".join(drone_lines) + "\n", encoding="utf-8")
    print(f"\n  image transfer: link={link_count} copy={copy_count} skip={skip_count}", flush=True)
    if skip_count > 0:
        print(f"  WARN: {skip_count} skips with prefixed names should be 0 -- check for repeated (src_split,fname) records", flush=True)

    # ---- data.yaml ----
    yml = f"""# S9 original 4,087 pool, dedup+cluster-split (ablation against S11 methodology)
path: {str(OUT_ROOT).replace(chr(92), '/')}
train: train/images
val: val/images
test: test/images
nc: 1
names:
  - drone
"""
    (OUT_ROOT / "data.yaml").write_text(yml, encoding="utf-8")
    print(f"  data.yaml: {OUT_ROOT / 'data.yaml'}", flush=True)

    # ---- log ----
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["cluster_id", "canonical_src_split", "canonical_file",
                     "cluster_size", "kept_count", "assigned_new_split", "kept_files"])
        canon_to_split = {}
        for split, recs in by_split.items():
            for rec in recs:
                canon_to_split[(rec[0], rec[1])] = split
        for cid, (canon, all_m, kept) in enumerate(cluster_data):
            wr.writerow([
                cid, canon[0], canon[1],
                len(all_m), len(kept),
                canon_to_split.get((canon[0], canon[1]), "?"),
                ";".join(f"{m[0]}/{m[1]}->{m[0]}__{m[1]}" for m in kept),
            ])
    print(f"  log: {LOG}", flush=True)

    # ---- verify cross-split residual ----
    print(f"\n[verify] cross-split residual (must be 0)...", flush=True)
    vh = verify_cross_split_zero(by_split)
    for k, v in vh.items():
        print(f"  {k}: {v}", flush=True)

    # ---- final summary ----
    print(f"\n{'='*70}", flush=True)
    print(f"S9 ABLATION DEDUP — FINAL", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  original images:               {len(jobs)}", flush=True)
    print(f"    bird-only dropped:           {dropped_no_drone}", flush=True)
    print(f"  drone-bearing input:           {len(kept_recs)}", flush=True)
    print(f"  unique clusters (h<=5):        {n_clusters}", flush=True)
    print(f"  kept after cap N={CLUSTER_CAP}:           {total_kept}", flush=True)
    print(f"  split  train/val/test:         {n_tr}/{n_va}/{n_te}", flush=True)
    print(f"  cross-split residual total:    {sum(vh.values())}", flush=True)
    print(f"\n  Output: {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
