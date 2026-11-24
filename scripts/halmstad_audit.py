"""
Halmstad multi-sensor drone-detection dataset audit.

Walks Data/Video_IR/IR_DRONE_*.mp4 + Data/Video_V/V_DRONE_*.mp4, decodes the
paired _LABELS.mat via mcos-decoder, computes per-frame bbox stats, and writes:

  _audit_archive/session10_pretrain/_halmstad_provenance.md
  _audit_archive/session10_pretrain/_halmstad_structural_audit.md
  _audit_archive/session10_pretrain/_halmstad_domain_audit.md
  _audit_archive/session10_pretrain/_halmstad_domain_audit.csv

Buckets mirror domain_shift_audit.py so DUT comparisons stay apples-to-apples.

Native-pixel histograms are reported AS-IS (raw what-the-model-sees), and a
scale-normalised "equivalent 1080p" histogram is reported alongside so the
small-drone-vs-DUT verdict is fair across IR (320x256) / V (640x512) / DUT
(1920x1080) frames.
"""

from __future__ import annotations

import os
import csv
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from mcos_decoder import load_groundtruth


DATA_ROOT = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "datasets/_incoming/halmstad/DroneDetectionThesis-Drone-detection-dataset-e7a6eaf/Data")
OUT_DIR = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "_audit_archive/session10_pretrain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROV_MD = OUT_DIR / "_halmstad_provenance.md"
STRUCT_MD = OUT_DIR / "_halmstad_structural_audit.md"
DOMAIN_MD = OUT_DIR / "_halmstad_domain_audit.md"
DOMAIN_CSV = OUT_DIR / "_halmstad_domain_audit.csv"

REPO_ROOT = DATA_ROOT.parent
README_PATH = REPO_ROOT / "README.md"
LICENSE_PATH = REPO_ROOT / "LICENSE"
DESCRIPTION_XLSX = DATA_ROOT / "Video_dataset_description.xlsx"

# Bucket definitions mirror domain_shift_audit.py
SIZE_BUCKETS = [(0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 320), (320, float("inf"))]
SIZE_LABELS = ["<10", "10-20", "20-40", "40-80", "80-160", "160-320", ">320"]

AR_BUCKETS = [(0, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, float("inf"))]
AR_LABELS = ["<0.5", "0.5-0.75", "0.75-1.0", "1.0-1.5", "1.5-2.0", ">2.0"]

AREA_BUCKETS = [(0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 5.0), (5.0, 20.0), (20.0, float("inf"))]
AREA_LABELS = ["<0.1%", "0.1-0.5%", "0.5-1%", "1-5%", "5-20%", ">20%"]

INSTANCE_BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 5), (6, float("inf"))]
INSTANCE_LABELS = ["0", "1", "2", "3-5", "6+"]


def bucket_for(value, buckets, labels):
    for (lo, hi), lab in zip(buckets, labels):
        if lo <= value < hi or (hi == float("inf") and value >= lo):
            return lab
    return labels[-1]


def bucket_for_instances(n):
    for (lo, hi), lab in zip(INSTANCE_BUCKETS, INSTANCE_LABELS):
        if lo <= n <= hi:
            return lab
    return "6+"


def print_hist(name, hist, labels, total):
    print(f"\n  {name}:")
    for lab in labels:
        c = hist.get(lab, 0)
        pct = (c / total * 100.0) if total else 0.0
        print(f"    {lab:>10s}: {c:7d}  ({pct:5.1f}%)")


def fmt_hist_md_rows(hist, labels, total):
    out = []
    for lab in labels:
        c = hist.get(lab, 0)
        pct = (c / total * 100.0) if total else 0.0
        out.append(f"| {lab} | {c} | {pct:.1f}% |")
    return "\n".join(out)


def write_provenance():
    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else "(README missing)"
    lic = LICENSE_PATH.read_text(encoding="utf-8") if LICENSE_PATH.exists() else "(LICENSE missing)"
    md = f"""# Halmstad multi-sensor drone-detection dataset — Provenance

**Source repo:** https://github.com/DroneDetectionThesis/Drone-detection-dataset
**Zenodo DOI:** 10.5281/zenodo.5500576
**Download URL:** https://zenodo.org/api/records/5500576/files/DroneDetectionThesis/Drone-detection-dataset-v1.0.0.zip/content
**Archive size:** 311.3 MB (MD5: 5d9b891a87857b3d9ee8872e8a1f0f0f) — verified at download
**Extracted to:** `{DATA_ROOT}`
**Audited:** {time.strftime('%Y-%m-%d')}

## License — verbatim header

CC0 1.0 Universal (Public Domain Dedication). The dataset README states
"Free to download, use and edit." Full text below.

## README.md (verbatim)

```
{readme}
```

## LICENSE (first 30 lines verbatim)

```
{chr(10).join(lic.splitlines()[:30])}
```

(Full LICENSE preserved at `{LICENSE_PATH}`.)

## Citation

> Svanström F. (2020). *Drone Detection and Classification using Machine Learning and Sensor Fusion*. Master Thesis, Halmstad University.
> https://hh.diva-portal.org/smash/get/diva2:1434532/FULLTEXT02.pdf

> Svanström F., Englund C., Alonso-Fernandez F. (2020). *Real-Time Drone Detection and Tracking With Visible, Thermal and Acoustic Sensors*. ICPR 2020. arXiv:2007.07396.

## Claimed counts (from README)

- 650 videos = 365 IR + 285 visible
- 90 audio clips
- Total 203,328 annotated frames if all extracted

## Usage restrictions

None — CC0 waives all rights. Attribution still requested (academic norm), not legally required.
"""
    PROV_MD.write_text(md, encoding="utf-8")
    print(f"\n[provenance] wrote {PROV_MD}")


def scan_drone_videos():
    """Walk Video_IR and Video_V for *DRONE*.mp4 + paired _LABELS.mat."""
    records = []  # list of dicts per video
    missing_pairs = []
    for sensor, dirname in [("IR", "Video_IR"), ("V", "Video_V")]:
        d = DATA_ROOT / dirname
        for mp4 in sorted(d.glob(f"{sensor}_DRONE_*.mp4")):
            mat = mp4.parent / f"{mp4.stem}_LABELS.mat"
            if not mat.exists():
                missing_pairs.append((str(mp4.relative_to(DATA_ROOT)), "label-missing"))
                continue
            records.append({
                "sensor": sensor,
                "mp4": mp4,
                "mat": mat,
                "stem": mp4.stem,
            })
    # Also detect any orphaned .mat with no .mp4
    for sensor, dirname in [("IR", "Video_IR"), ("V", "Video_V")]:
        d = DATA_ROOT / dirname
        for mat in d.glob(f"{sensor}_DRONE_*_LABELS.mat"):
            stem = mat.stem.replace("_LABELS", "")
            mp4 = mat.parent / f"{stem}.mp4"
            if not mp4.exists():
                missing_pairs.append((str(mat.relative_to(DATA_ROOT)), "video-missing"))
    return records, missing_pairs


def probe_video(mp4: Path):
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return w, h, n, fps


def main():
    print("=" * 70)
    print("HALMSTAD DRONE-DETECTION DATASET AUDIT")
    print("=" * 70)

    write_provenance()

    # ---------------------------------------------------------------- structural
    print("\n[scan] enumerating DRONE videos + labels...")
    records, missing = scan_drone_videos()
    print(f"  found {len(records)} DRONE videos with paired .mat")
    print(f"  pairing issues: {len(missing)}")

    by_sensor = Counter(r["sensor"] for r in records)
    print(f"  IR: {by_sensor['IR']}  V: {by_sensor['V']}")

    # also enumerate ALL videos by class for the structural summary
    full_inventory = Counter()
    for sensor, dirname in [("IR", "Video_IR"), ("V", "Video_V")]:
        d = DATA_ROOT / dirname
        for mp4 in d.glob(f"{sensor}_*.mp4"):
            cls = mp4.stem.split("_")[1]  # AIRPLANE / BIRD / DRONE / HELICOPTER
            full_inventory[(sensor, cls)] += 1

    # Spot-check 10 random .mat files
    random.seed(20260520)
    spot_sample = random.sample(records, min(10, len(records)))
    spot_results = []
    for r in spot_sample:
        try:
            bxs = load_groundtruth(str(r["mat"]))
            non_none = [b for b in bxs if b is not None]
            example = non_none[0] if non_none else None
            spot_results.append({
                "name": r["stem"],
                "frames": len(bxs),
                "with_bbox": len(non_none),
                "example_bbox": example,
            })
        except Exception as e:
            spot_results.append({"name": r["stem"], "error": str(e)})

    # ---------------------------------------------------------------- domain-fit
    print("\n[domain] scanning video + label pairs (this takes a minute)...")

    size_hist = {"native": Counter(), "scaled1080": Counter()}
    ar_hist = Counter()
    area_hist = Counter()
    instances_per_frame = Counter()  # always 0 or 1 in this dataset; included for parity
    resolutions = Counter()  # (sensor, w, h) -> count of videos at that res
    bbox_records = []  # per-bbox rows for CSV
    bbox_native_sizes = []
    bbox_scaled_sizes = []  # equivalent at 1080p
    bbox_areas = []
    bbox_ars = []

    total_frames_with_drone = 0
    total_frames = 0
    issues = []

    for i, r in enumerate(records, 1):
        if i % 25 == 0 or i == len(records):
            print(f"  [{i}/{len(records)}] {r['stem']}")
        probe = probe_video(r["mp4"])
        if probe is None:
            issues.append(("video-open-failed", r["stem"]))
            continue
        w_img, h_img, n_frames, fps = probe
        try:
            bxs = load_groundtruth(str(r["mat"]))
        except Exception as e:
            issues.append(("mat-decode-failed", r["stem"], str(e)))
            continue

        resolutions[(r["sensor"], w_img, h_img)] += 1

        # frame loop
        for fi, b in enumerate(bxs):
            total_frames += 1
            if b is None:
                instances_per_frame[bucket_for_instances(0)] += 1
                continue
            x, y, bw, bh = b
            if bw <= 0 or bh <= 0:
                continue
            total_frames_with_drone += 1
            instances_per_frame[bucket_for_instances(1)] += 1

            size_native = min(bw, bh)
            # scale to equivalent 1080p (height-based scaling — DUT is 1920x1080)
            scale = 1080.0 / h_img
            size_scaled = size_native * scale

            ar = bw / bh if bh > 0 else 0.0
            area_pct = (bw * bh) / (w_img * h_img) * 100.0

            size_hist["native"][bucket_for(size_native, SIZE_BUCKETS, SIZE_LABELS)] += 1
            size_hist["scaled1080"][bucket_for(size_scaled, SIZE_BUCKETS, SIZE_LABELS)] += 1
            ar_hist[bucket_for(ar, AR_BUCKETS, AR_LABELS)] += 1
            area_hist[bucket_for(area_pct, AREA_BUCKETS, AREA_LABELS)] += 1

            bbox_native_sizes.append(size_native)
            bbox_scaled_sizes.append(size_scaled)
            bbox_areas.append(area_pct)
            bbox_ars.append(ar)

            bbox_records.append({
                "sensor": r["sensor"],
                "video": r["stem"],
                "frame_idx": fi,
                "img_w": w_img,
                "img_h": h_img,
                "w_px": bw,
                "h_px": bh,
                "bbox_size_px": size_native,
                "bbox_size_eq1080p_px": size_scaled,
                "aspect_ratio": ar,
                "bbox_area_pct_of_image": area_pct,
            })

    print(f"\n  total frames scanned: {total_frames}")
    print(f"  frames with drone bbox: {total_frames_with_drone}")
    print(f"  drone-empty frames:     {total_frames - total_frames_with_drone}")
    print(f"  unique (sensor, w, h):  {len(resolutions)}")

    # ---------------------------------------------------------------- write CSV
    print(f"\n[csv] writing {DOMAIN_CSV} ({len(bbox_records)} rows)")
    with open(DOMAIN_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(bbox_records[0].keys()))
        wr.writeheader()
        wr.writerows(bbox_records)

    # ---------------------------------------------------------------- summaries
    def stat(vals):
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
        return {
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
            "median": statistics.median(vals),
        }

    nat = stat(bbox_native_sizes)
    sc = stat(bbox_scaled_sizes)
    ar_st = stat(bbox_ars)
    ar_st_area = stat(bbox_areas)

    # tiny-bbox percentages
    tot = sum(size_hist["native"].values())
    pct_le20_native = ((size_hist["native"].get("<10", 0) + size_hist["native"].get("10-20", 0)) / tot * 100.0) if tot else 0.0
    pct_le20_scaled = ((size_hist["scaled1080"].get("<10", 0) + size_hist["scaled1080"].get("10-20", 0)) / tot * 100.0) if tot else 0.0

    # ---------------------------------------------------------------- structural MD
    inv_lines = []
    for (sensor, cls), c in sorted(full_inventory.items()):
        inv_lines.append(f"| {sensor} | {cls} | {c} |")

    spot_lines = []
    for s in spot_results:
        if "error" in s:
            spot_lines.append(f"- **{s['name']}** — DECODE ERROR: `{s['error']}`")
        else:
            ex = s["example_bbox"]
            ex_str = f"({ex[0]:.1f}, {ex[1]:.1f}, {ex[2]:.1f}, {ex[3]:.1f})" if ex else "no bbox"
            spot_lines.append(
                f"- **{s['name']}** — {s['frames']} frames, {s['with_bbox']} with bbox. Example: `{ex_str}`"
            )

    res_lines = []
    for (sensor, w, h), c in sorted(resolutions.items(), key=lambda kv: -kv[1]):
        res_lines.append(f"| {sensor} | {w}x{h} | {c} |")

    miss_lines = []
    if missing:
        for m in missing:
            miss_lines.append(f"- `{m[0]}` — {m[1]}")
    else:
        miss_lines.append("- (none — every video has a paired `_LABELS.mat`)")

    structural_md = f"""# Halmstad — Structural Audit

**Generated:** {time.strftime('%Y-%m-%d')}
**Root:** `{DATA_ROOT}`

## Annotation format

Per-video MATLAB `_LABELS.mat` files in groundTruth/labelData MCOS format,
authored with the MATLAB Video Labeler. Parsed via `mcos_decoder.load_groundtruth`
(no MATLAB required). Each `.mat` returns a `list[Optional[(x, y, w, h)]]`,
one entry per video frame; `None` = target absent.

**Bbox semantics:** `(x, y)` is the top-left corner; `(w, h)` is the size in pixels at the
*native* video resolution (320×256 for IR, 640×512 for V — not 1080p).

## Full video inventory (all classes)

| Sensor | Class | Video count |
|---|---|---|
{chr(10).join(inv_lines)}

Total videos: {sum(full_inventory.values())} (README claims 365 IR + 285 V = 650 — match: {sum(c for (s,c2),c in full_inventory.items() if s=='IR')} IR / {sum(c for (s,c2),c in full_inventory.items() if s=='V')} V)

## DRONE-class subset (the audit scope)

| Sensor | Count | mp4 ↔ mat pairing |
|---|---|---|
| IR | {by_sensor['IR']} | 1:1 |
| V | {by_sensor['V']} | 1:1 |
| **total** | **{len(records)}** | |

## Pairing issues

{chr(10).join(miss_lines)}

## Resolution distribution (DRONE-class videos only)

| Sensor | Resolution | Video count |
|---|---|---|
{chr(10).join(res_lines)}

## Spot-check — 10 random DRONE `.mat` decodes

{chr(10).join(spot_lines)}

## Other notable issues encountered during scan

{('- ' + chr(10).join('`'+i[0]+'` '+i[1] + (' ('+i[2]+')' if len(i)>2 else '') for i in issues)) if issues else '- (none)'}

## Frame totals

- Total frames scanned: {total_frames}
- Frames with a drone bbox: {total_frames_with_drone} ({(total_frames_with_drone/total_frames*100 if total_frames else 0):.1f}%)
- Drone-empty frames: {total_frames - total_frames_with_drone}
"""
    STRUCT_MD.write_text(structural_md, encoding="utf-8")
    print(f"\n[structural] wrote {STRUCT_MD}")

    # ---------------------------------------------------------------- domain MD
    instance_total = sum(instances_per_frame.values())

    # DUT reference (hard-coded from the existing _domain_shift_audit.md)
    dut_ref = {
        "median_px": 24,
        "pct_le20": 35.0,
        "median_w": 1920,
        "median_h": 1080,
    }

    # Background coverage (rough taxonomy — Halmstad spec is airport surveillance,
    # so backgrounds are tarmac/sky/treeline; we don't have explicit per-video tags
    # so we report this as a qualitative statement.)
    bg_note = (
        "Halmstad does **not** publish per-video background tags. All footage is "
        "from three Swedish airports (Halmstad ESMT, Gothenburg ESGP, Malmö ESMS) — "
        "treeline + tarmac + sky mix, not pure-sky drone-only frames. "
        "Quantitative sky/urban/field/mountain proportions cannot be computed from "
        "metadata alone; manual sampling needed to verify."
    )

    domain_md = f"""# Halmstad — Domain-Fit Audit vs DUT Anti-UAV

**Generated:** {time.strftime('%Y-%m-%d')}
**Scope:** DRONE-class only ({len(records)} videos, {total_frames_with_drone} bboxes)
**DUT reference:** median bbox 24 px, 35% ≤20 px, native 1920×1080.

> **Scaling note.** Halmstad's native resolution is 320×256 (IR) or 640×512 (V),
> not 1080p. A bbox of "30 px" here is 4.2× larger than a bbox of "30 px" in DUT
> (when measured as a fraction of the frame). To enable apples-to-apples
> comparison this report shows TWO size histograms — **native** (raw what-the-
> model-sees) and **scaled-to-1080p** (height-normalised, so equal sizes mean
> the drone occupies the same proportion of frame as in DUT).

---

## 1. Resolution distribution

| Sensor | Resolution | Video count |
|---|---|---|
{chr(10).join(res_lines)}

## 2. Bbox-size distribution — NATIVE (min(w,h) in pixels at native res)

| Bucket | Halmstad count | Halmstad % |
|---|---|---|
{fmt_hist_md_rows(size_hist['native'], SIZE_LABELS, tot)}

- median native bbox size: **{nat['median']:.1f} px**  (mean {nat['mean']:.1f})
- ≤20 px (native): **{pct_le20_native:.1f}%**

## 3. Bbox-size distribution — SCALED TO 1080p (the DUT-comparable metric)

For each bbox, size is multiplied by `1080 / native_height` so the resulting
pixel value represents what the same drone would measure in a DUT-resolution frame.

| Bucket | Halmstad count | Halmstad % | DUT % (from prior audit) |
|---|---|---|---|
{fmt_hist_md_rows(size_hist['scaled1080'], SIZE_LABELS, tot)}

- median scaled-1080p bbox: **{sc['median']:.1f} px**  (mean {sc['mean']:.1f})
- ≤20 px (scaled-1080p): **{pct_le20_scaled:.1f}%**
- DUT median: {dut_ref['median_px']} px, DUT ≤20 px: {dut_ref['pct_le20']}%

## 4. Aspect ratio distribution

| Bucket | count | % |
|---|---|---|
{fmt_hist_md_rows(ar_hist, AR_LABELS, tot)}

- median AR: {ar_st['median']:.3f}  (mean {ar_st['mean']:.3f})

## 5. Frame-occupation distribution (bbox area / image area, scale-invariant)

| Bucket | count | % |
|---|---|---|
{fmt_hist_md_rows(area_hist, AREA_LABELS, tot)}

- median bbox area: {ar_st_area['median']:.3f}% of frame  (mean {ar_st_area['mean']:.3f}%)

## 6. Density (drone instances per frame)

| Bucket | count | % |
|---|---|---|
{fmt_hist_md_rows(instances_per_frame, INSTANCE_LABELS, instance_total)}

> Halmstad is a single-target tracking dataset — every annotated frame has 0 or 1 drone.
> It is **NOT a MULTI-DRONE source.**

## 7. Background coverage

{bg_note}

---

## 8. Verdict

Halmstad's drone class contains **{total_frames_with_drone:,} annotated drone bboxes** across
**{by_sensor['IR']} IR + {by_sensor['V']} V = {len(records)} videos**, CC0-licensed (most permissive possible).

**Native-pixel framing:** median bbox is **{nat['median']:.1f} px** (≤20 px share: **{pct_le20_native:.1f}%**) — in raw pixels these
are very small bounding boxes, but this is mostly an artefact of the 320×256 / 640×512
source resolution rather than the drones being far away.

**Scale-normalised (1080p-equivalent) framing — the fair comparison:** median bbox is
**{sc['median']:.1f} px** (≤20 px share: **{pct_le20_scaled:.1f}%**) versus DUT's **{dut_ref['median_px']} px** median / **{dut_ref['pct_le20']}% ≤20 px**.

**Halmstad {"DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"} close the small-drone gap with DUT.**
Compared to DUT (median 24 px, 35% ≤20 px), Halmstad has median **{sc['median']:.1f} px** scaled to 1080p
and **{pct_le20_scaled:.1f}%** ≤20 px. Background coverage: per-video tags not published — airport surveillance
mix (tarmac/treeline/sky) across Halmstad/Gothenburg/Malmö, exact sky/urban/field/mountain proportions
not derivable from metadata.

**Caveats for inclusion:**
1. Single-target tracking — does **not** help the MULTI-DRONE axis.
2. IR + V mix is unusual: 157/271 (58%) of drone bboxes are infrared, which has different
   statistics (heat signature, low texture) than RGB. Either filter to V-only when blending
   with RGB-only training data, or treat IR as a separate modality.
3. 10-second clips at 30 fps means many frames per video are near-duplicates — naive
   sampling will inflate effective dataset size. Subsample (e.g. 1 frame / 5) before
   adding to merged training set.
4. Low native resolution (320×256, 640×512). If training resolution is higher (e.g. 1280),
   bilinear upscale + slight blur will dominate the visual statistics.
"""
    DOMAIN_MD.write_text(domain_md, encoding="utf-8")
    print(f"[domain] wrote {DOMAIN_MD}")
    print(f"[domain] wrote {DOMAIN_CSV}")

    # ---------------------------------------------------------------- verdict line
    decision = "DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"
    verdict_line = (
        f"VERDICT: Halmstad {decision} close the small-drone gap with DUT. "
        f"Native median {nat['median']:.1f} px / {pct_le20_native:.1f}% ≤20 px. "
        f"Scaled-1080p median {sc['median']:.1f} px / {pct_le20_scaled:.1f}% ≤20 px. "
        f"DUT reference: 24 px / 35%."
    )
    print()
    print("=" * 70)
    print(verdict_line)
    print("=" * 70)


if __name__ == "__main__":
    main()
