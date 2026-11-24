#!/usr/bin/env python3
"""
pHash threshold-sensitivity audit (reviewer gap P4) — with clustering.

For Hamming thresholds {3,5,8} reports, per dataset:
  - near-duplicate pairs
  - images with >=1 near-duplicate (count + %)
  - connected-component clusters (= distinct "scenes")  -> effective unique images
  - largest cluster
and cross-dataset near-duplicate pairs (source-independence check).

The headline reviewer statistic is "% of images with a near-twin" and "effective
unique images": it shows a NAIVE random split would scatter near-identical frames
across train/test (leakage), motivating the leak-guarded split.

Speed: image hashes are cached to outputs/_phash_cache_<name>.npz, so re-runs skip
the slow hashing step. Hamming is numpy-vectorised (SWAR popcount over uint64).

Run locally:
    pip install imagehash pillow numpy
    python scripts/phash_threshold_sensitivity.py
"""
import os
from pathlib import Path
import csv, itertools, time
import numpy as np
import imagehash
from PIL import Image

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
OUT  = ROOT / "outputs" / "phash_threshold_sensitivity.csv"
CACHE_DIR = ROOT / "outputs"
THRESHOLDS = [3, 5, 8]
HASH_SIZE = 8  # 64-bit pHash, matches leakage_check.py
EXTS = {".jpg", ".jpeg", ".png"}

SOURCES = {
    "det_fly": ROOT / "datasets" / "det_fly_yolo",
    "tib_net": ROOT / "datasets" / "tib_net_yolo",
    # add e.g. "dut": ROOT / "datasets" / "dut_antiuav"  for the critical DUT check
}

_M1=np.uint64(0x5555555555555555); _M2=np.uint64(0x3333333333333333)
_M4=np.uint64(0x0f0f0f0f0f0f0f0f); _H01=np.uint64(0x0101010101010101)
_one=np.uint64(1); _two=np.uint64(2); _four=np.uint64(4); _s56=np.uint64(56)

def popcount64(x):
    x = x - ((x >> _one) & _M1)
    x = (x & _M2) + ((x >> _two) & _M2)
    x = (x + (x >> _four)) & _M4
    return (x * _H01) >> _s56

def to_uint64(h):
    packed = np.packbits(h.hash.flatten().astype(np.uint8))
    return np.uint64(int.from_bytes(packed.tobytes(), "big"))

def hash_dir(name, root):
    cache = CACHE_DIR / f"_phash_cache_{name}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        print(f"  {name}: loaded {len(d['bits'])} cached hashes")
        return d["bits"].astype(np.uint64)
    bits = []
    for p in root.rglob("*"):
        if p.suffix.lower() in EXTS:
            try: bits.append(to_uint64(imagehash.phash(Image.open(p), hash_size=HASH_SIZE)))
            except Exception: pass
    bits = np.array(bits, dtype=np.uint64)
    np.savez(cache, bits=bits)
    print(f"  {name}: hashed {len(bits)} images (cached)")
    return bits

class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a: self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[ra] = rb

def within_stats(bits, thr):
    n = len(bits); uf = UF(n); pairs = 0; has_dup = np.zeros(n, bool)
    for i in range(n):
        ham = popcount64(bits[i+1:] ^ bits[i])          # vs all j>i
        js = np.nonzero(ham <= thr)[0] + (i + 1)
        if js.size:
            pairs += int(js.size); has_dup[i] = True; has_dup[js] = True
            for j in js: uf.union(i, int(j))
    roots = {uf.find(i) for i in range(n)}
    comp_sizes = {}
    for i in range(n):
        r = uf.find(i); comp_sizes[r] = comp_sizes.get(r, 0) + 1
    largest = max(comp_sizes.values()) if comp_sizes else 0
    return dict(n=n, pairs=pairs, with_dup=int(has_dup.sum()),
                pct_with_dup=round(100*has_dup.sum()/n, 1),
                clusters=len(roots), largest=largest,
                pct_redundant=round(100*(n-len(roots))/n, 1))

def cross_pairs(b1, b2, thr):
    c = 0
    for x in b1: c += int((popcount64(b2 ^ x) <= thr).sum())
    return c

def main():
    t0 = time.time()
    print("Loading / hashing image sets...")
    H = {name: hash_dir(name, root) for name, root in SOURCES.items() if root.exists()}
    names = list(H)
    rows = [["check", "hamming", "metric", "value"]]
    for thr in THRESHOLDS:
        for name in names:
            s = within_stats(H[name], thr)
            for k in ["n","pairs","with_dup","pct_with_dup","clusters","largest","pct_redundant"]:
                rows.append([f"within:{name}", thr, k, s[k]])
            print(f"[H<={thr}] {name}: {s['with_dup']}/{s['n']} imgs have a near-twin "
                  f"({s['pct_with_dup']}%); {s['clusters']} clusters (effective unique); "
                  f"largest={s['largest']}; {s['pct_redundant']}% redundant")
        for a, b in itertools.combinations(names, 2):
            c = cross_pairs(H[a], H[b], thr)
            rows.append([f"cross:{a}-{b}", thr, "pairs", c])
            print(f"[H<={thr}] cross {a}-{b}: {c} pairs")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f: csv.writer(f).writerows(rows)
    print(f"\nWrote {OUT}  ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
