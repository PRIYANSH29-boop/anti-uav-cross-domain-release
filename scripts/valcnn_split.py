"""
ValCNN group-aware split + leakage verification.

Loads the 1488 sampled positive crops and 775 hard-negative crops, builds groups
via union-find on (source_frame OR pHash hamming<=5) across the WHOLE pool
(cross-label included), then does a stratified greedy 70/20/10 split with whole
groups assigned to one split. Copies crops into an ImageFolder layout and runs
an independent post-split leakage check.

Outputs:
  datasets/valcnn/{train,val,test}/{drone,bird}/<crop>.jpg
  datasets/valcnn/_split_manifest.csv
"""
import os
import csv
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import imagehash

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
VC = ROOT / "datasets" / "valcnn"
POS_DIR = VC / "positives_raw"
NEG_DIR = VC / "hard_negatives_raw"
POS_REPORT = VC / "_positive_harvest_report.csv"
NEG_REPORT = VC / "_harvest_report.csv"
SPLIT_MANIFEST = VC / "_split_manifest.csv"

PHASH_HAMMING_THRESHOLD = 5
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.20, "test": 0.10}
RANDOM_SEED = 42


def union_find(n):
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
    return find, union


def main():
    rng = random.Random(RANDOM_SEED)
    VC.mkdir(parents=True, exist_ok=True)

    # --- load crop records (1488 positives + 775 negatives) ---
    print("[load] reading manifests...")
    items = []  # {crop_file, src_dir, source_frame, sub_source, label}
    with open(POS_REPORT) as f:
        for r in csv.DictReader(f):
            if r["in_sample"] != "1":
                continue
            items.append({
                "crop_file": r["crop_file"],
                "src_dir": POS_DIR,
                "source_frame": r["source_frame"],
                "sub_source": r["sub_source"],
                "label": "drone",
            })
    n_pos = len(items)
    with open(NEG_REPORT) as f:
        for r in csv.DictReader(f):
            items.append({
                "crop_file": r["crop_file"],
                "src_dir": NEG_DIR,
                "source_frame": r["source_frame"],
                "sub_source": r["sub_source"],
                "label": "bird",
            })
    n_neg = len(items) - n_pos
    print(f"[load] positives={n_pos}  negatives={n_neg}  total={len(items)}")

    # --- STEP 1: compute global pHashes ---
    print("[phash] hashing all crops...")
    t0 = time.time()
    hashes = []
    for r in items:
        h = imagehash.phash(Image.open(r["src_dir"] / r["crop_file"]).convert("RGB"))
        hashes.append(h)
    print(f"[phash] done in {time.time()-t0:.0f}s ({len(hashes)} hashes)")

    # --- STEP 1 cont'd: union-find groups across the full pool ---
    print(f"[group] union-find (source_frame OR pHash<={PHASH_HAMMING_THRESHOLD})...")
    find, union = union_find(len(items))

    # source_frame edges (label-namespaced so a stem reused across pos/neg can't merge —
    # pos/neg share no source frames anyway, but namespace for safety)
    by_src = defaultdict(list)
    for i, r in enumerate(items):
        by_src[(r["label"], r["source_frame"])].append(i)
    for grp in by_src.values():
        for j in grp[1:]:
            union(grp[0], j)

    # pHash near-dup edges (cross-label included — strictest interpretation)
    t1 = time.time()
    n = len(items)
    edge_phash = 0
    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if hi - hashes[j] <= PHASH_HAMMING_THRESHOLD:
                union(i, j)
                edge_phash += 1
    print(f"[group] phash-edges added: {edge_phash}  ({time.time()-t1:.0f}s)")

    # canonical group IDs
    canonical = {}
    group_ids = []
    for i in range(n):
        r = find(i)
        if r not in canonical:
            canonical[r] = len(canonical)
        group_ids.append(canonical[r])
    n_groups = len(canonical)
    for i, gid in enumerate(group_ids):
        items[i]["group_id"] = gid
    print(f"[group] groups: {n_groups}  (avg size {n/n_groups:.2f})")

    # Cross-label group check (FYI — should usually be 0)
    group_labels = defaultdict(set)
    for r in items:
        group_labels[r["group_id"]].add(r["label"])
    cross_label_groups = sum(1 for v in group_labels.values() if len(v) > 1)
    print(f"[group] cross-label groups (drone+bird linked): {cross_label_groups}")

    # --- STEP 2: stratified greedy split ---
    print("\n[split] stratified greedy 70/20/10 (seed=42)...")

    # Per-group aggregate metadata
    groups = defaultdict(lambda: {"items": [], "label": None, "sub_sources": Counter()})
    for r in items:
        g = groups[r["group_id"]]
        g["items"].append(r)
        g["label"] = r["label"]  # all same since cross-label groups are 0
        g["sub_sources"][r["sub_source"]] += 1
    # majority sub_source per group (ties broken arbitrarily — same sub_source within group is the norm)
    for g in groups.values():
        g["sub_source"] = g["sub_sources"].most_common(1)[0][0]
        g["size"] = len(g["items"])

    # Group strata: (label, sub_source). Within each stratum, assign whole groups to the split currently most under-target.
    strata = defaultdict(list)
    for gid, g in groups.items():
        strata[(g["label"], g["sub_source"])].append((gid, g["size"]))

    split_groups = {"train": set(), "val": set(), "test": set()}
    split_counts_by_stratum = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})

    for stratum, gs in strata.items():
        stratum_total = sum(s for _, s in gs)
        target = {sp: stratum_total * frac for sp, frac in SPLIT_FRACTIONS.items()}
        # shuffle then sort largest-first (largest-job-first is more balanced)
        rng.shuffle(gs)
        gs.sort(key=lambda x: -x[1])
        cur = {"train": 0, "val": 0, "test": 0}
        for gid, sz in gs:
            # pick split with largest (target - cur) — most under-target
            sp = max(SPLIT_FRACTIONS.keys(), key=lambda s: target[s] - cur[s])
            split_groups[sp].add(gid)
            cur[sp] += sz
        for sp in cur:
            split_counts_by_stratum[stratum][sp] = cur[sp]

    # Attach split assignment to items
    for r in items:
        for sp, gset in split_groups.items():
            if r["group_id"] in gset:
                r["split"] = sp
                break

    # --- STEP 4: write manifest CSV ---
    print(f"[csv] writing {SPLIT_MANIFEST}")
    with open(SPLIT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "crop_file", "label", "split", "group_id", "sub_source", "source_frame",
        ])
        w.writeheader()
        for r in items:
            w.writerow({
                "crop_file": r["crop_file"],
                "label": r["label"],
                "split": r["split"],
                "group_id": r["group_id"],
                "sub_source": r["sub_source"],
                "source_frame": r["source_frame"],
            })

    # --- STEP 2 cont'd: copy crops into ImageFolder layout ---
    print("[copy] building ImageFolder layout (datasets/valcnn/{train,val,test}/{drone,bird}/)...")
    for sp in ("train", "val", "test"):
        for lab in ("drone", "bird"):
            (VC / sp / lab).mkdir(parents=True, exist_ok=True)
    copied = 0
    for r in items:
        dst = VC / r["split"] / r["label"] / r["crop_file"]
        if not dst.exists():
            shutil.copy2(r["src_dir"] / r["crop_file"], dst)
        copied += 1
    print(f"[copy] copied {copied} crops")

    # --- STEP 3: post-split leakage verification (INDEPENDENT pass) ---
    print(f"\n[leak] cross-split pHash check (hamming<={PHASH_HAMMING_THRESHOLD})...")
    splits = [r["split"] for r in items]
    cross_split_phash_pairs = []
    t2 = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            if splits[i] != splits[j]:
                if hashes[i] - hashes[j] <= PHASH_HAMMING_THRESHOLD:
                    cross_split_phash_pairs.append((
                        items[i]["crop_file"], splits[i],
                        items[j]["crop_file"], splits[j],
                        int(hashes[i] - hashes[j]),
                    ))
    print(f"[leak] cross-split pHash<=5 pairs: {len(cross_split_phash_pairs)}  ({time.time()-t2:.0f}s)")

    # source_frame uniqueness
    sf_to_splits = defaultdict(set)
    for r in items:
        sf_to_splits[(r["label"], r["source_frame"])].add(r["split"])
    sf_violations = [k for k, v in sf_to_splits.items() if len(v) > 1]
    print(f"[leak] source_frames spanning splits: {len(sf_violations)}")

    # Group uniqueness (sanity — by construction groups belong to one split)
    g_to_splits = defaultdict(set)
    for r in items:
        g_to_splits[r["group_id"]].add(r["split"])
    g_violations = [k for k, v in g_to_splits.items() if len(v) > 1]
    print(f"[leak] groups spanning splits: {len(g_violations)}")

    # --- STEP 4: REPORT ---
    print("\n" + "=" * 60)
    print("STEP 3 — LEAKAGE CHECK")
    print("=" * 60)
    print(f"  cross-split pHash<=5 pairs:    {len(cross_split_phash_pairs)}   (target: 0)")
    print(f"  source_frames in >1 split:     {len(sf_violations)}   (target: 0)")
    print(f"  groups in >1 split:            {len(g_violations)}   (target: 0)")
    leakage_clean = (len(cross_split_phash_pairs) == 0
                     and len(sf_violations) == 0
                     and len(g_violations) == 0)
    print(f"  CLEAN: {leakage_clean}")
    if cross_split_phash_pairs[:5]:
        print("  example pairs (would have been violations):")
        for p in cross_split_phash_pairs[:5]:
            print(f"    {p}")

    print("\n" + "=" * 60)
    print("STEP 4 — FINAL COUNTS & DISTRIBUTIONS")
    print("=" * 60)
    per_split = defaultdict(lambda: Counter())
    for r in items:
        per_split[r["split"]][r["label"]] += 1
    print(f"  {'split':6s}  {'total':>6s}  {'drone':>6s}  {'bird':>6s}  {'pos:neg':>8s}  {'tgt%':>5s}  {'got%':>5s}")
    total_all = len(items)
    for sp in ("train", "val", "test"):
        d = per_split[sp]["drone"]
        b = per_split[sp]["bird"]
        tot = d + b
        ratio = (d / b) if b > 0 else float("inf")
        tgt_pct = SPLIT_FRACTIONS[sp] * 100
        got_pct = tot / total_all * 100
        print(f"  {sp:6s}  {tot:>6d}  {d:>6d}  {b:>6d}  {ratio:>6.2f}:1  {tgt_pct:>4.0f}%  {got_pct:>4.1f}%")

    print("\n  sub-source distribution per split (positives):")
    pos_sub_by_split = defaultdict(Counter)
    for r in items:
        if r["label"] == "drone":
            pos_sub_by_split[r["split"]][r["sub_source"]] += 1
    pos_subs = sorted({s for d in pos_sub_by_split.values() for s in d})
    header = f"    {'sub_source':25s}" + "".join(f"{sp:>8s}" for sp in ("train","val","test"))
    print(header)
    for s in pos_subs:
        row = f"    {s:25s}"
        for sp in ("train", "val", "test"):
            row += f"{pos_sub_by_split[sp][s]:>8d}"
        print(row)

    print("\n  sub-source distribution per split (negatives):")
    neg_sub_by_split = defaultdict(Counter)
    for r in items:
        if r["label"] == "bird":
            neg_sub_by_split[r["split"]][r["sub_source"]] += 1
    neg_subs = sorted({s for d in neg_sub_by_split.values() for s in d})
    print(header)
    for s in neg_subs:
        row = f"    {s:25s}"
        for sp in ("train", "val", "test"):
            row += f"{neg_sub_by_split[sp][s]:>8d}"
        print(row)

    print("\n  artifacts:")
    print(f"    manifest:    {SPLIT_MANIFEST}")
    print(f"    layout root: {VC}")
    print(f"    splits:      datasets/valcnn/{{train,val,test}}/{{drone,bird}}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
