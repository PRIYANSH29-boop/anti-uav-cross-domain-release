"""
Dedup four datasets via pHash union-find clusters, then split on clusters.

Input:
  _audit_archive/session11_pretrain/_phashes_cache.csv
  datasets/{det_fly,tib_net,halmstad_ir,halmstad_v}_yolo/...   (YOLO trees)

Algorithm per dataset:
  1. Load all (split, file, hash) records from the phash cache.
  2. Build union-find over all images using edges = pairs with hamming <= 5.
  3. Collect connected components (clusters).
  4. Pick ONE canonical per cluster (deterministic: sort by (split, file)).
  5. Random-shuffle canonicals with seed=42, slice 70/20/10 -> train/val/test.
  6. Hardlink (fallback copy) canonical image into the new dedup tree, copy label.
  7. Verify cross-split hamming<=5 == 0 (by construction).

Outputs:
  datasets/{name}_yolo_dedup/{train,val,test}/{images,labels}/   (+ data.yaml)
  _audit_archive/session11_pretrain/_{name}_dedup_log.csv
    (one row per cluster: cluster_id, canonical, members, assigned_split)

Originals are NOT modified. _yolo trees stay in place for rollback / evidence.
"""

from __future__ import annotations

import csv
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
AUDIT_DIR = PROJECT_ROOT / "_audit_archive" / "session11_pretrain"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

CACHE = AUDIT_DIR / "_phashes_cache.csv"

HAM_THRESHOLD = 5
SEED = 42
RATIOS = (0.70, 0.20, 0.10)
CLUSTER_CAP = 5  # per-cluster max members retained; bigger clusters are random-subsampled

DATASETS = {
    "det_fly": {
        "yolo_root": PROJECT_ROOT / "datasets" / "det_fly_yolo",
        "dedup_root": PROJECT_ROOT / "datasets" / "det_fly_yolo_dedup",
        "splits_in_source": True,   # source has train/val/test
    },
    "tib_net": {
        "yolo_root": PROJECT_ROOT / "datasets" / "tib_net_yolo",
        "dedup_root": PROJECT_ROOT / "datasets" / "tib_net_yolo_dedup",
        "splits_in_source": True,
    },
    "halmstad_ir": {
        "yolo_root": PROJECT_ROOT / "datasets" / "halmstad_ir_yolo",
        "dedup_root": PROJECT_ROOT / "datasets" / "halmstad_ir_yolo_dedup",
        "splits_in_source": False,  # source has just "all"
    },
    "halmstad_v": {
        "yolo_root": PROJECT_ROOT / "datasets" / "halmstad_v_yolo",
        "dedup_root": PROJECT_ROOT / "datasets" / "halmstad_v_yolo_dedup",
        "splits_in_source": False,
    },
}


def load_cache(path: Path):
    """Returns dict dataset -> list of (split, file, hash_int)."""
    out = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["dataset"]].append((row["split"], row["file"], int(row["hash_hex"], 16)))
    return out


def popcount_u64(x_arr):
    """SWAR popcount fallback if numpy < 2.0."""
    x = x_arr - ((x_arr >> 1) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> 2) & np.uint64(0x3333333333333333))
    x = (x + (x >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> 56).astype(np.int32)


def build_clusters(records, threshold=HAM_THRESHOLD):
    """Union-find over records using hamming<=threshold edges. Return list of components.

    Each component is a list of indices into `records`.
    """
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


def pick_kept_members(component, records, cap=CLUSTER_CAP, seed=SEED):
    """Return (canonical, kept_members). canonical = deterministic lowest (split, file).

    kept_members is up to `cap` records from the cluster:
      - cluster size <= cap: keep all
      - cluster size  > cap: keep canonical + (cap-1) deterministic random samples
        from the remaining members.

    Always returns at least the canonical.
    """
    members = [records[i] for i in component]
    members.sort(key=lambda r: (r[0], r[1]))
    canonical = members[0]
    if len(members) <= cap:
        return canonical, members
    rest = members[1:]
    # Seed by canonical so the subset is stable across runs even if cluster ordering changes
    rng = random.Random(seed ^ hash((canonical[0], canonical[1])))
    sampled = rng.sample(rest, cap - 1)
    return canonical, [canonical] + sampled


def assign_splits_by_cluster(cluster_kept, ratios=RATIOS, seed=SEED):
    """Operate on whole CLUSTERS, not individual records.

    cluster_kept: list of lists of records (one inner list per cluster, the kept members).
    Random-shuffle the list of clusters with `seed`; slice the cluster list 70/20/10;
    flatten each split into its records.
    """
    rng = random.Random(seed)
    idxs = list(range(len(cluster_kept)))
    rng.shuffle(idxs)
    n = len(idxs)
    n_train_c = int(round(n * ratios[0]))
    n_val_c = int(round(n * ratios[1]))
    n_test_c = n - n_train_c - n_val_c
    train_clusters = [cluster_kept[k] for k in idxs[:n_train_c]]
    val_clusters   = [cluster_kept[k] for k in idxs[n_train_c:n_train_c + n_val_c]]
    test_clusters  = [cluster_kept[k] for k in idxs[n_train_c + n_val_c:]]
    by_split = {
        "train": [r for cl in train_clusters for r in cl],
        "val":   [r for cl in val_clusters   for r in cl],
        "test":  [r for cl in test_clusters  for r in cl],
    }
    return by_split, (len(by_split["train"]), len(by_split["val"]), len(by_split["test"])), (n_train_c, n_val_c, n_test_c)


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


def source_paths_for(ds_name, ds_cfg, rec):
    """Return (image_path, label_path) for a record in the original YOLO tree."""
    yolo_root = ds_cfg["yolo_root"]
    split, fname, _ = rec
    if ds_cfg["splits_in_source"]:
        img = yolo_root / split / "images" / fname
        lbl = yolo_root / split / "labels" / (Path(fname).stem + ".txt")
    else:
        # halmstad: source is always 'all/'
        img = yolo_root / "all" / "images" / fname
        lbl = yolo_root / "all" / "labels" / (Path(fname).stem + ".txt")
    return img, lbl


def write_data_yaml(dedup_root: Path):
    yml = f"""# Auto-generated by dedup_and_split.py
path: {str(dedup_root).replace(chr(92), '/')}
train: train/images
val: val/images
test: test/images
nc: 1
names:
  - drone
"""
    (dedup_root / "data.yaml").write_text(yml, encoding="utf-8")


def verify_cross_split_zero(by_split, threshold=HAM_THRESHOLD):
    """Cross-check the freshly-assigned splits. Returns (hits_train_val, hits_train_test, hits_val_test).

    All should be 0 by construction (every cluster goes to exactly one split).
    """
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
    tv = vec_pairs(by_split["train"], by_split["val"])
    tt = vec_pairs(by_split["train"], by_split["test"])
    vt = vec_pairs(by_split["val"], by_split["test"])
    return tv, tt, vt


def process_dataset(name: str, cfg: dict, all_records: dict):
    print(f"\n{'='*70}\n[{name}]\n{'='*70}", flush=True)
    records = all_records[name]
    n_total = len(records)
    print(f"  total images in cache: {n_total}", flush=True)

    # ---- build clusters ----
    t0 = time.time()
    comps = build_clusters(records)
    n_clusters = len(comps)
    cluster_sizes = Counter(len(c) for c in comps)
    print(f"  clusters: {n_clusters}  (singletons: {cluster_sizes.get(1, 0)})  ({(time.time()-t0):.1f}s)", flush=True)
    print(f"  size distribution: {dict(sorted(cluster_sizes.items())[:10])}{'...' if len(cluster_sizes)>10 else ''}", flush=True)
    largest = max(len(c) for c in comps)
    print(f"  largest cluster: {largest} members", flush=True)

    # ---- pick up to CLUSTER_CAP members per cluster ----
    cluster_data = []   # list of (canonical, all_members, kept_members)
    cluster_kept = []   # list of lists of records (for split assignment)
    for comp in comps:
        all_members = [records[i] for i in comp]
        all_members.sort(key=lambda r: (r[0], r[1]))
        canonical, kept = pick_kept_members(comp, records)
        cluster_data.append((canonical, all_members, kept))
        cluster_kept.append(kept)
    total_kept = sum(len(k) for k in cluster_kept)
    print(f"  cluster cap N={CLUSTER_CAP}: kept {total_kept} of {n_total} ({100*total_kept/n_total:.1f}%)", flush=True)

    # ---- assign splits (by cluster, so all kept members of a cluster share a split) ----
    by_split, (n_tr, n_va, n_te), (cl_tr, cl_va, cl_te) = assign_splits_by_cluster(cluster_kept)
    print(f"  splits (clusters):  train={cl_tr}  val={cl_va}  test={cl_te}", flush=True)
    print(f"  splits (images):    train={n_tr}  val={n_va}  test={n_te}", flush=True)

    # ---- write new tree ----
    dedup_root = cfg["dedup_root"]
    if dedup_root.exists():
        print(f"  WARN: {dedup_root} already exists -- removing and rebuilding", flush=True)
        shutil.rmtree(dedup_root)
    for split in ("train", "val", "test"):
        (dedup_root / split / "images").mkdir(parents=True, exist_ok=True)
        (dedup_root / split / "labels").mkdir(parents=True, exist_ok=True)

    link_count = 0
    copy_count = 0
    missing_src = 0
    for split, recs in by_split.items():
        for rec in recs:
            src_img, src_lbl = source_paths_for(name, cfg, rec)
            if not src_img.exists():
                missing_src += 1
                continue
            dst_img = dedup_root / split / "images" / rec[1]
            dst_lbl = dedup_root / split / "labels" / (Path(rec[1]).stem + ".txt")
            r = link_or_copy(src_img, dst_img)
            if r == "link":
                link_count += 1
            elif r == "copy":
                copy_count += 1
            if src_lbl.exists():
                shutil.copy2(src_lbl, dst_lbl)
    print(f"  image transfer: link={link_count} copy={copy_count} missing-src={missing_src}", flush=True)

    write_data_yaml(dedup_root)
    print(f"  wrote data.yaml at {dedup_root}", flush=True)

    # ---- log ----
    log_path = AUDIT_DIR / f"_{name}_dedup_log.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["cluster_id", "canonical_split_src", "canonical_file",
                     "cluster_size", "kept_count", "assigned_new_split",
                     "kept_files", "all_member_files"])
        canon_to_split = {}
        for split, recs in by_split.items():
            for rec in recs:
                canon_to_split[(rec[0], rec[1])] = split
        for cid, (canon, all_members, kept) in enumerate(cluster_data):
            wr.writerow([
                cid,
                canon[0], canon[1],
                len(all_members),
                len(kept),
                canon_to_split.get((canon[0], canon[1]), "?"),
                ";".join(f"{m[0]}/{m[1]}" for m in kept),
                ";".join(f"{m[0]}/{m[1]}" for m in all_members),
            ])
    print(f"  dedup log: {log_path}", flush=True)

    # ---- verify cross-split == 0 ----
    print(f"  verifying cross-split hits...", flush=True)
    tv, tt, vt = verify_cross_split_zero(by_split)
    print(f"    train x val:  {tv}", flush=True)
    print(f"    train x test: {tt}", flush=True)
    print(f"    val   x test: {vt}", flush=True)

    return {
        "name": name,
        "n_total_in_cache": n_total,
        "n_clusters": n_clusters,
        "n_kept": total_kept,
        "n_dropped": n_total - total_kept,
        "largest_cluster": largest,
        "n_train": n_tr, "n_val": n_va, "n_test": n_te,
        "n_train_clusters": cl_tr, "n_val_clusters": cl_va, "n_test_clusters": cl_te,
        "verify_tv": tv, "verify_tt": tt, "verify_vt": vt,
        "dedup_root": str(dedup_root),
    }


def main():
    print("=" * 70, flush=True)
    print("DEDUP + SPLIT (Det-Fly, TIB-Net, Halmstad IR, Halmstad V)", flush=True)
    print("=" * 70, flush=True)

    all_records = load_cache(CACHE)
    for k, v in all_records.items():
        print(f"  loaded {k}: {len(v)}", flush=True)

    summaries = []
    for name, cfg in DATASETS.items():
        if name not in all_records:
            print(f"WARN: no cache entries for {name}, skipping", flush=True)
            continue
        s = process_dataset(name, cfg, all_records)
        summaries.append(s)

    # ---- final summary table ----
    print(f"\n{'='*70}\nFINAL SUMMARY  (cluster cap N={CLUSTER_CAP})\n{'='*70}", flush=True)
    hdr = f"  {'dataset':<13s} {'cached':>7s} {'clusters':>9s} {'kept':>6s} {'dropped':>8s} {'train':>6s} {'val':>5s} {'test':>5s} {'cross-split':>11s}"
    print(hdr, flush=True)
    for s in summaries:
        resid = s["verify_tv"] + s["verify_tt"] + s["verify_vt"]
        print(f"  {s['name']:<13s} {s['n_total_in_cache']:>7d} {s['n_clusters']:>9d} {s['n_kept']:>6d} {s['n_dropped']:>8d} {s['n_train']:>6d} {s['n_val']:>5d} {s['n_test']:>5d} {resid:>11d}", flush=True)

    total_dropped = sum(s['n_dropped'] for s in summaries)
    total_kept = sum(s['n_kept'] for s in summaries)
    total_train = sum(s['n_train'] for s in summaries)
    total_val = sum(s['n_val'] for s in summaries)
    total_test = sum(s['n_test'] for s in summaries)
    print(f"\n  TOTAL kept across all 4 datasets:               {total_kept}", flush=True)
    print(f"  TOTAL dropped:                                  {total_dropped}", flush=True)
    print(f"  Merged training pool (train splits):            {total_train}", flush=True)
    print(f"  Merged val:                                      {total_val}", flush=True)
    print(f"  Merged test:                                     {total_test}", flush=True)


if __name__ == "__main__":
    main()
