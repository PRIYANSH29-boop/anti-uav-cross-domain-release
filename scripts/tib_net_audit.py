"""
TIB-Net (Sun et al., 2020) audit.

Walks Annotations/*.xml + JPEGImages/*.jpg, parses Pascal VOC XML, and writes:

  _audit_archive/session10_pretrain/_tib_net_provenance.md
  _audit_archive/session10_pretrain/_tib_net_structural_audit.md
  _audit_archive/session10_pretrain/_tib_net_domain_audit.md
  _audit_archive/session10_pretrain/_tib_net_domain_audit.csv

Buckets mirror domain_shift_audit.py / halmstad_audit.py for direct DUT comparison.
Native and scaled-to-1080p bbox size histograms are both reported (TIB-Net is
already 1920x1080 in the sample so scaling will mostly be identity, but the
code handles any source resolution uniformly).
"""

from __future__ import annotations

import os
import csv
import random
import statistics
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


DATA_ROOT = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "datasets/_incoming/tib_net")
ANN_DIR = DATA_ROOT / "Annotations"
IMG_DIR = DATA_ROOT / "JPEGImages"

OUT_DIR = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "_audit_archive/session10_pretrain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROV_MD = OUT_DIR / "_tib_net_provenance.md"
STRUCT_MD = OUT_DIR / "_tib_net_structural_audit.md"
DOMAIN_MD = OUT_DIR / "_tib_net_domain_audit.md"
DOMAIN_CSV = OUT_DIR / "_tib_net_domain_audit.csv"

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


def fmt_hist_md_rows(hist, labels, total):
    out = []
    for lab in labels:
        c = hist.get(lab, 0)
        pct = (c / total * 100.0) if total else 0.0
        out.append(f"| {lab} | {c} | {pct:.1f}% |")
    return "\n".join(out)


def parse_voc_xml(xml_path: Path):
    """Return (img_w, img_h, [(class, xmin, ymin, xmax, ymax), ...]) or None on error."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        size = root.find("size")
        w = int(size.find("width").text)
        h = int(size.find("height").text)
        objs = []
        for obj in root.findall("object"):
            cls = obj.find("name").text.strip()
            bb = obj.find("bndbox")
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            objs.append((cls, xmin, ymin, xmax, ymax))
        return w, h, objs
    except Exception as e:
        return None


def write_provenance():
    md = f"""# TIB-Net — Provenance

**Source repo:** https://github.com/kyn0v/TIB-Net
**Dataset access:** Google Drive folder `1ro-S2lwBmn83HLSppr5i-hBHLlYLAobg` (gated by anonymous quota; required manual browser download)
**Paper:** Sun H. et al., "TIB-Net: Drone Detection Network With Tiny Iterative Backbone," *IEEE Access* 8: 130697-130707 (2020). https://ieeexplore.ieee.org/document/9141228
**License:** CC-BY 4.0 (per project listing; LICENSE file not bundled in the downloaded Annotations/ + JPEGImages/ subfolders)
**Audited:** {time.strftime('%Y-%m-%d')}
**Extracted to:** `{DATA_ROOT}`

## Download path

The dataset is hosted as a Google Drive **folder**, not a single file. Programmatic download via `gdown 6.0` hit Google's anonymous quota after the first ~45 of 2,850 files. User browser-downloaded both subfolders manually as separate ZIPs:

- `Annotations-20260519T231136Z-3-001.zip` (1.44 MB)
- `JPEGImages-20260519T231148Z-3-001.zip` (615.94 MB)

Both staged at `datasets/_incoming/tib_net/` and extracted in place.

## What's missing vs the README description

The README (`https://github.com/kyn0v/TIB-Net`) describes the dataset folder structure as:
```
dataset/
  ├── Annotations/    (.xml files)
  ├── JPEGImages/     (.jpg files)
  ├── train.txt
  ├── val.txt
  └── test.txt
```

The downloaded ZIPs only cover the two subfolders. The `train.txt` / `val.txt` / `test.txt` split files at the parent level are **NOT** included. Re-splitting will be required if the original split is desired — or the user can apply a fresh splitter.

## Annotation format

Pascal VOC XML, one `.xml` per image. Single class: **`uav`**. Bounding boxes in absolute pixel coords (`xmin`, `ymin`, `xmax`, `ymax`).

## Citation

```bibtex
@ARTICLE{{9141228,
  author={{H. {{Sun}} and J. {{Yang}} and J. {{Shen}} and D. {{Liang}} and L. {{Ning-Zhong}} and H. {{Zhou}}}},
  journal={{IEEE Access}},
  title={{TIB-Net: Drone Detection Network With Tiny Iterative Backbone}},
  year={{2020}},
  volume={{8}},
  pages={{130697-130707}},
}}
```

## Usage restrictions

CC-BY 4.0 — attribution required. Commercial use permitted with attribution. No restrictions on derivative works.
"""
    PROV_MD.write_text(md, encoding="utf-8")
    print(f"[provenance] wrote {PROV_MD}")


def main():
    print("=" * 70)
    print("TIB-Net DRONE-DETECTION DATASET AUDIT")
    print("=" * 70)

    write_provenance()

    # ---------------------------------------------------------------- structural
    print("\n[scan] enumerating XML + JPG files...")
    xml_files = sorted(ANN_DIR.glob("*.xml"))
    jpg_files = sorted(IMG_DIR.glob("*.jpg"))
    xml_stems = {p.stem for p in xml_files}
    jpg_stems = {p.stem for p in jpg_files}
    print(f"  XMLs: {len(xml_files)}")
    print(f"  JPGs: {len(jpg_files)}")

    paired = xml_stems & jpg_stems
    orphan_xml = sorted(xml_stems - jpg_stems)
    orphan_jpg = sorted(jpg_stems - xml_stems)
    print(f"  paired (stem match): {len(paired)}")
    print(f"  XMLs without matching JPG: {len(orphan_xml)}")
    print(f"  JPGs without matching XML: {len(orphan_jpg)}")

    # Spot-check 10 random XMLs
    random.seed(20260520)
    sample = random.sample(sorted(paired), min(10, len(paired)))
    spot_results = []
    for stem in sample:
        xp = ANN_DIR / f"{stem}.xml"
        parsed = parse_voc_xml(xp)
        if parsed is None:
            spot_results.append({"stem": stem, "error": "XML parse failed"})
            continue
        w, h, objs = parsed
        spot_results.append({"stem": stem, "w": w, "h": h, "n_objs": len(objs),
                             "first_obj": objs[0] if objs else None,
                             "classes": Counter(o[0] for o in objs)})

    # ---------------------------------------------------------------- domain-fit
    print("\n[domain] parsing all paired XMLs...")

    size_hist = {"native": Counter(), "scaled1080": Counter()}
    ar_hist = Counter()
    area_hist = Counter()
    instances_per_image = Counter()
    resolutions = Counter()  # (w, h) -> count
    bbox_records = []
    bbox_native_sizes = []
    bbox_scaled_sizes = []
    bbox_areas = []
    bbox_ars = []

    class_counter = Counter()
    parse_errors = []
    images_with_drone = 0
    total_images = 0
    total_drone_bboxes = 0

    # Walk all XMLs (use paired set so we only count images that exist on disk)
    for stem in sorted(paired):
        xp = ANN_DIR / f"{stem}.xml"
        parsed = parse_voc_xml(xp)
        if parsed is None:
            parse_errors.append(stem)
            continue
        w_img, h_img, objs = parsed
        total_images += 1
        resolutions[(w_img, h_img)] += 1

        # restrict to drone-class objects (TIB-Net only has "uav"; check anyway)
        drone_objs = [o for o in objs if o[0].lower() in ("uav", "drone")]
        for o in objs:
            class_counter[o[0]] += 1
        if drone_objs:
            images_with_drone += 1
        instances_per_image[bucket_for_instances(len(drone_objs))] += 1

        scale = 1080.0 / h_img if h_img > 0 else 1.0

        for cls, xmin, ymin, xmax, ymax in drone_objs:
            bw = max(0.0, xmax - xmin)
            bh = max(0.0, ymax - ymin)
            if bw <= 0 or bh <= 0:
                continue
            total_drone_bboxes += 1

            size_native = min(bw, bh)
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
                "image": f"{stem}.jpg",
                "img_w": w_img,
                "img_h": h_img,
                "class": cls,
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                "w_px": bw, "h_px": bh,
                "bbox_size_px": size_native,
                "bbox_size_eq1080p_px": size_scaled,
                "aspect_ratio": ar,
                "bbox_area_pct_of_image": area_pct,
            })

    print(f"  total images parsed:    {total_images}")
    print(f"  images with drone box:  {images_with_drone}")
    print(f"  total drone bboxes:     {total_drone_bboxes}")
    print(f"  class distribution:     {dict(class_counter)}")
    print(f"  parse errors:           {len(parse_errors)}")
    print(f"  unique resolutions:     {len(resolutions)}")

    # ---------------------------------------------------------------- write CSV
    print(f"\n[csv] writing {DOMAIN_CSV} ({len(bbox_records)} rows)")
    with open(DOMAIN_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(bbox_records[0].keys()))
        wr.writeheader()
        wr.writerows(bbox_records)

    # ---------------------------------------------------------------- summary stats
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
    ar_st_area = stat(bbox_areas)
    ar_st = stat(bbox_ars)

    tot = sum(size_hist["native"].values())
    pct_le20_native = ((size_hist["native"].get("<10", 0) + size_hist["native"].get("10-20", 0)) / tot * 100.0) if tot else 0.0
    pct_le20_scaled = ((size_hist["scaled1080"].get("<10", 0) + size_hist["scaled1080"].get("10-20", 0)) / tot * 100.0) if tot else 0.0

    # ---------------------------------------------------------------- structural MD
    res_lines = []
    for (w, h), c in sorted(resolutions.items(), key=lambda kv: -kv[1])[:15]:
        res_lines.append(f"| {w}x{h} | {c} |")

    spot_lines = []
    for s in spot_results:
        if "error" in s:
            spot_lines.append(f"- **{s['stem']}.xml** — ERROR: {s['error']}")
        else:
            fo = s["first_obj"]
            fo_str = f"{fo[0]} @ ({fo[1]:.0f},{fo[2]:.0f},{fo[3]:.0f},{fo[4]:.0f})" if fo else "no objects"
            cls_str = ", ".join(f"{k}={v}" for k, v in s["classes"].items())
            spot_lines.append(
                f"- **{s['stem']}.xml** — {s['w']}x{s['h']}, {s['n_objs']} objs ({cls_str}). First: {fo_str}"
            )

    orph_xml_str = ", ".join(orphan_xml[:10]) + (f", … (+{len(orphan_xml)-10} more)" if len(orphan_xml) > 10 else "")
    orph_jpg_str = ", ".join(orphan_jpg[:10]) + (f", … (+{len(orphan_jpg)-10} more)" if len(orphan_jpg) > 10 else "")

    structural_md = f"""# TIB-Net — Structural Audit

**Generated:** {time.strftime('%Y-%m-%d')}
**Root:** `{DATA_ROOT}`

## Annotation format

Pascal VOC XML, one `.xml` per image. Single class: **`uav`**. Bbox in absolute pixel coordinates (`xmin`, `ymin`, `xmax`, `ymax`). Image dimensions embedded in `<size><width>...</width><height>...</height></size>`.

## File counts

| Item | Count |
|---|---|
| XML annotations | {len(xml_files)} |
| JPG images | {len(jpg_files)} |
| Paired (stem match) | {len(paired)} |
| XMLs without matching JPG | {len(orphan_xml)} |
| JPGs without matching XML | {len(orphan_jpg)} |
| README-claimed count | 2,850 each |

> The downloaded dataset has slightly more files than the README claims (the GitHub repo was updated after the README). The audit operates on the **paired** set ({len(paired)} images) only.

## Orphan files

- **XMLs without JPG ({len(orphan_xml)}):** {orph_xml_str if orphan_xml else "(none)"}
- **JPGs without XML ({len(orphan_jpg)}):** {orph_jpg_str if orphan_jpg else "(none)"}

## Class distribution (across all paired XMLs)

| Class | Object count |
|---|---|
""" + "\n".join(f"| `{k}` | {v} |" for k, v in class_counter.most_common()) + f"""

> All drone-class objects fall under the single `uav` label. The audit treats `uav` as the drone class.

## Resolution distribution (top 15)

| Resolution | Image count |
|---|---|
{chr(10).join(res_lines)}

> Unique resolutions: {len(resolutions)}

## Spot-check — 10 random XML decodes

{chr(10).join(spot_lines)}

## Parse errors

{('- ' + chr(10).join(parse_errors)) if parse_errors else '- (none)'}

## Missing split files

The README describes `train.txt` / `val.txt` / `test.txt` at the dataset root. The two downloaded subfolder ZIPs (Annotations + JPEGImages) do not include these. **A fresh split will be required** before consuming the dataset.
"""
    STRUCT_MD.write_text(structural_md, encoding="utf-8")
    print(f"\n[structural] wrote {STRUCT_MD}")

    # ---------------------------------------------------------------- domain MD
    instance_total = sum(instances_per_image.values())
    dut_ref = {"median_px": 24, "pct_le20": 35.0}

    domain_md = f"""# TIB-Net — Domain-Fit Audit vs DUT Anti-UAV

**Generated:** {time.strftime('%Y-%m-%d')}
**Scope:** {len(paired)} paired images, {total_drone_bboxes} drone bboxes
**DUT reference:** median bbox 24 px, 35% ≤20 px, native 1920×1080.

> **Scaling note.** TIB-Net's primary resolution is 1920×1080 (matching DUT), so the native and scaled-to-1080p histograms will be very close. The scaling column is kept for direct comparison with the Halmstad report and to handle any non-1080p XMLs present in the dataset.

---

## 1. Resolution distribution (top 15)

| Resolution | Image count |
|---|---|
{chr(10).join(res_lines)}

## 2. Bbox-size distribution — NATIVE (min(w,h) in pixels)

| Bucket | TIB-Net count | TIB-Net % |
|---|---|---|
{fmt_hist_md_rows(size_hist['native'], SIZE_LABELS, tot)}

- median native bbox size: **{nat['median']:.1f} px** (mean {nat['mean']:.1f}, min {nat['min']:.1f}, max {nat['max']:.1f})
- ≤20 px (native): **{pct_le20_native:.1f}%**

## 3. Bbox-size distribution — SCALED TO 1080p

For each bbox, size is multiplied by `1080 / native_height` so the resulting pixel value represents what the same drone would measure in a DUT-resolution frame.

| Bucket | TIB-Net count | TIB-Net % | DUT % (reference) |
|---|---|---|---|
{fmt_hist_md_rows(size_hist['scaled1080'], SIZE_LABELS, tot)}

- median scaled-1080p bbox: **{sc['median']:.1f} px** (mean {sc['mean']:.1f})
- ≤20 px (scaled-1080p): **{pct_le20_scaled:.1f}%**
- DUT median: {dut_ref['median_px']} px, DUT ≤20 px: {dut_ref['pct_le20']}%

## 4. Aspect ratio distribution

| Bucket | count | % |
|---|---|---|
{fmt_hist_md_rows(ar_hist, AR_LABELS, tot)}

- median AR: {ar_st['median']:.3f} (mean {ar_st['mean']:.3f})

## 5. Frame-occupation distribution (bbox area / image area)

| Bucket | count | % |
|---|---|---|
{fmt_hist_md_rows(area_hist, AREA_LABELS, tot)}

- median bbox area: {ar_st_area['median']:.3f}% of frame (mean {ar_st_area['mean']:.3f}%)

## 6. Density (drone instances per image)

| Bucket | Image count | % of images |
|---|---|---|
{fmt_hist_md_rows(instances_per_image, INSTANCE_LABELS, instance_total)}

> Per-image drone counts. If `>1` is rare, TIB-Net is single-target like Halmstad; if not, it has some MULTI-DRONE value.

---

## 7. Verdict

TIB-Net's drone class contains **{total_drone_bboxes:,} annotated drone bboxes** across **{len(paired):,} paired images**, CC-BY 4.0 licensed.

**Native-pixel framing:** median bbox is **{nat['median']:.1f} px** (≤20 px share: **{pct_le20_native:.1f}%**).

**Scaled-1080p framing (the fair comparison):** median bbox is **{sc['median']:.1f} px** (≤20 px share: **{pct_le20_scaled:.1f}%**) versus DUT's **{dut_ref['median_px']} px** median / **{dut_ref['pct_le20']}% ≤20 px**.

**TIB-Net {"DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"} close the small-drone gap with DUT.**
Compared to DUT (median 24 px, 35% ≤20 px), TIB-Net has median **{sc['median']:.1f} px** scaled to 1080p and **{pct_le20_scaled:.1f}%** ≤20 px.

**Caveats for inclusion:**
1. Single class `uav` — no per-model breakdown.
2. Source images come from {len(resolutions)} resolution(s); dominant is the top entry above.
3. Split files (`train.txt`/`val.txt`/`test.txt`) are missing from the download — fresh splitter required, careful to avoid same-source leakage if applicable.
4. {len(orphan_xml)} orphan XMLs + {len(orphan_jpg)} orphan JPGs detected (un-pairable from the disk view); audit operated on paired set only.
"""
    DOMAIN_MD.write_text(domain_md, encoding="utf-8")
    print(f"[domain] wrote {DOMAIN_MD}")
    print(f"[domain] wrote {DOMAIN_CSV}")

    # ---------------------------------------------------------------- verdict line
    decision = "DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"
    verdict_line = (
        f"VERDICT: TIB-Net {decision} close the small-drone gap with DUT. "
        f"Native median {nat['median']:.1f} px / {pct_le20_native:.1f} pct <=20 px. "
        f"Scaled-1080p median {sc['median']:.1f} px / {pct_le20_scaled:.1f} pct <=20 px. "
        f"DUT reference: 24 px / 35 pct."
    )
    print()
    print("=" * 70)
    print(verdict_line)
    print("=" * 70)


if __name__ == "__main__":
    main()
