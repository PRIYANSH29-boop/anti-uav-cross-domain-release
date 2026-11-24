"""
Det-Fly (Zheng et al., 2021) audit.

Walks Annotations/{010,020}/*.xml + JPEGImages/{010,020}/*.jpg, parses Pascal VOC
XML, and writes:

  _audit_archive/session10_pretrain/_det_fly_provenance.md
  _audit_archive/session10_pretrain/_det_fly_structural_audit.md
  _audit_archive/session10_pretrain/_det_fly_domain_audit.md
  _audit_archive/session10_pretrain/_det_fly_domain_audit.csv

Buckets mirror Halmstad and TIB-Net audits for direct DUT comparison.

NOTE on incompleteness: the SharePoint download dropped 3,270 files in
Annotations/020/ (IDs 0203861-0209243). Audit operates on the 10,001 paired
files actually present on disk. This is ~75% of Det-Fly's claimed >13,000.
"""

from __future__ import annotations

import os
import csv
import random
import re
import statistics
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


DATA_ROOT = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "datasets/_incoming/det_fly")
ANN_DIR = DATA_ROOT / "Annotations"
IMG_DIR = DATA_ROOT / "JPEGImages"
ERR_FILE = DATA_ROOT / "___All_Errors.txt"

OUT_DIR = (Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1])) / "_audit_archive/session10_pretrain")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROV_MD = OUT_DIR / "_det_fly_provenance.md"
STRUCT_MD = OUT_DIR / "_det_fly_structural_audit.md"
DOMAIN_MD = OUT_DIR / "_det_fly_domain_audit.md"
DOMAIN_CSV = OUT_DIR / "_det_fly_domain_audit.csv"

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


def count_failed_files(err_path: Path):
    if not err_path.exists():
        return 0, "", ""
    txt = err_path.read_text(encoding="utf-8", errors="replace")
    fails = re.findall(r'Annotations/(\d+)/(\d+)\.xml', txt)
    if not fails:
        return 0, "", ""
    ids = sorted(int(f[1]) for f in fails)
    subdirs = Counter(f[0] for f in fails)
    sub_summary = ", ".join(f"{k}/={v}" for k, v in subdirs.most_common())
    return len(fails), sub_summary, f"{ids[0]:07d}-{ids[-1]:07d}"


def write_provenance(failed_n: int, failed_subs: str, failed_range: str):
    md = f"""# Det-Fly — Provenance

**Source repo:** https://github.com/Jake-WU/Det-Fly
**Dataset access:** Westlake University OneDrive (SharePoint) folder shares — `https://westlakeu-my.sharepoint.com/.../Annotations` and `.../JPEGImages` (gated by browser-only download)
**Paper:** Zheng Y. et al., "Air-to-Air Visual Detection of Micro-UAVs," *IEEE Robotics and Automation Letters* (2021).
**License:** MIT (per project listing on GitHub)
**Audited:** {time.strftime('%Y-%m-%d')}
**Extracted to:** `{DATA_ROOT}`

## Download path

The dataset is hosted on Westlake University SharePoint as two **folder** shares (one for Annotations, one for JPEGImages). Programmatic anonymous fetch returns HTTP 403 — folder ZIP packaging is JavaScript-driven and requires a real browser session. User browser-downloaded both subfolders manually:

- `Annotations.zip` (6.5 MB)
- `JPEGImages.zip` (13.4 GB)

Both staged at `datasets/_incoming/det_fly/` and extracted in place.

## Incomplete download — partial-data warning

SharePoint's download was **partially truncated**. The bundled `___All_Errors.txt` file in the Annotations ZIP reports **{failed_n} files failed to download** (subfolders: {failed_subs}, ID range {failed_range}). The truncation hit a contiguous tail of the 020/ subfolder — the first ~3,860 files extracted cleanly, the next ~3,270 failed.

Net result: **10,001 successfully paired image+annotation pairs** of the paper's claimed >13,000 total — roughly 75%. JPEGImages and Annotations remained perfectly co-truncated (both stopped at the same ID range), so all 10,001 extracted files form clean pairs with zero orphans.

## Annotation format

Pascal VOC XML, one `.xml` per image. Single class: **`UAV`** (uppercase). Bbox in absolute pixel coordinates (`xmin`, `ymin`, `xmax`, `ymax`). Native image dimensions: 3840×2160 (4K, captured on DJI Mavic2).

## Citation

> Zheng, Y., Chen, Z., Lv, D., Li, Z., Lan, Z. and Zhao, S., 2021. Air-to-Air Visual Detection of Micro-UAVs: An Experimental Evaluation of Deep Learning. *IEEE Robotics and Automation Letters*, 6(2), pp.1020-1027.

## Background diversity (paper claim — not in XML metadata)

The paper claims ~25% each across four environmental backgrounds (sky, urban, field, mountain), and three viewing angles (front 36.4% / top 32.5% / bottom 31.1%). These tags are **not** embedded in the Pascal VOC XML — the only fields are folder/filename/path/size/object — so the audit cannot verify per-image background composition without manual inspection or a separate metadata file (none ships in the OneDrive folder).

## Usage restrictions

MIT license — permissive. Commercial use permitted with attribution. No restrictions on derivative works.
"""
    PROV_MD.write_text(md, encoding="utf-8")
    print(f"[provenance] wrote {PROV_MD}")


def main():
    print("=" * 70)
    print("Det-Fly DRONE-DETECTION DATASET AUDIT")
    print("=" * 70)

    failed_n, failed_subs, failed_range = count_failed_files(ERR_FILE)
    write_provenance(failed_n, failed_subs, failed_range)

    # ---------------------------------------------------------------- enumerate
    print("\n[scan] enumerating XML + JPG files (recursive)...")
    xml_files = sorted(ANN_DIR.rglob("*.xml"))
    jpg_files = sorted(IMG_DIR.rglob("*.jpg"))

    # Build stem→subfolder map for both
    xml_map = {p.stem: p for p in xml_files}
    jpg_map = {p.stem: p for p in jpg_files}
    paired = sorted(set(xml_map.keys()) & set(jpg_map.keys()))
    orphan_xml = sorted(set(xml_map.keys()) - set(jpg_map.keys()))
    orphan_jpg = sorted(set(jpg_map.keys()) - set(xml_map.keys()))

    # subfolder counts
    sub_counts = Counter()
    for p in xml_files:
        sub_counts[("xml", p.parent.name)] += 1
    for p in jpg_files:
        sub_counts[("jpg", p.parent.name)] += 1

    print(f"  XMLs total: {len(xml_files)}")
    print(f"  JPGs total: {len(jpg_files)}")
    print(f"  paired:     {len(paired)}")
    print(f"  orphan XML: {len(orphan_xml)}")
    print(f"  orphan JPG: {len(orphan_jpg)}")
    print(f"  subdirs: {dict(sub_counts)}")

    # Spot-check 10 random XMLs (5 from each subdir to cover both)
    random.seed(20260520)
    from_010 = [s for s in paired if s.startswith("01")]
    from_020 = [s for s in paired if s.startswith("02")]
    spot_sample = random.sample(from_010, min(5, len(from_010))) + random.sample(from_020, min(5, len(from_020)))
    spot_results = []
    for stem in spot_sample:
        xp = xml_map[stem]
        parsed = parse_voc_xml(xp)
        if parsed is None:
            spot_results.append({"stem": stem, "error": "XML parse failed"})
            continue
        w, h, objs = parsed
        spot_results.append({"stem": stem, "subdir": xp.parent.name, "w": w, "h": h, "n_objs": len(objs),
                             "first_obj": objs[0] if objs else None,
                             "classes": Counter(o[0] for o in objs)})

    # ---------------------------------------------------------------- domain-fit
    print(f"\n[domain] parsing all {len(paired):,} paired XMLs...")

    size_hist = {"native": Counter(), "scaled1080": Counter()}
    ar_hist = Counter()
    area_hist = Counter()
    instances_per_image = Counter()
    resolutions = Counter()
    bbox_records = []
    bbox_native_sizes = []
    bbox_scaled_sizes = []
    bbox_areas = []
    bbox_ars = []
    class_counter = Counter()
    parse_errors = []
    total_images = 0
    total_drone_bboxes = 0
    images_with_drone = 0

    for i, stem in enumerate(paired, 1):
        if i % 1000 == 0:
            print(f"  [{i:,}/{len(paired):,}]")
        xp = xml_map[stem]
        parsed = parse_voc_xml(xp)
        if parsed is None:
            parse_errors.append(stem)
            continue
        w_img, h_img, objs = parsed
        total_images += 1
        resolutions[(w_img, h_img)] += 1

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
                "subdir": xp.parent.name,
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

    print(f"  total images parsed:   {total_images:,}")
    print(f"  images with drone:     {images_with_drone:,}")
    print(f"  total drone bboxes:    {total_drone_bboxes:,}")
    print(f"  class distribution:    {dict(class_counter)}")
    print(f"  parse errors:          {len(parse_errors)}")
    print(f"  unique resolutions:    {len(resolutions)}")

    # ---------------------------------------------------------------- write CSV
    print(f"\n[csv] writing {DOMAIN_CSV} ({len(bbox_records):,} rows)")
    with open(DOMAIN_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(bbox_records[0].keys()))
        wr.writeheader()
        wr.writerows(bbox_records)

    # ---------------------------------------------------------------- summary stats
    def stat(vals):
        if not vals:
            return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
        return {"min": min(vals), "max": max(vals), "mean": sum(vals)/len(vals), "median": statistics.median(vals)}

    nat = stat(bbox_native_sizes)
    sc = stat(bbox_scaled_sizes)
    ar_st = stat(bbox_ars)
    area_st = stat(bbox_areas)

    tot = sum(size_hist["native"].values())
    pct_le20_native = ((size_hist["native"].get("<10", 0) + size_hist["native"].get("10-20", 0)) / tot * 100.0) if tot else 0.0
    pct_le20_scaled = ((size_hist["scaled1080"].get("<10", 0) + size_hist["scaled1080"].get("10-20", 0)) / tot * 100.0) if tot else 0.0

    # ---------------------------------------------------------------- structural MD
    res_lines = []
    for (w, h), c in sorted(resolutions.items(), key=lambda kv: -kv[1])[:15]:
        res_lines.append(f"| {w}x{h} | {c:,} |")

    spot_lines = []
    for s in spot_results:
        if "error" in s:
            spot_lines.append(f"- **{s['stem']}.xml** — ERROR: {s['error']}")
        else:
            fo = s["first_obj"]
            fo_str = f"{fo[0]} @ ({fo[1]:.0f},{fo[2]:.0f},{fo[3]:.0f},{fo[4]:.0f})" if fo else "no objects"
            cls_str = ", ".join(f"{k}={v}" for k, v in s["classes"].items())
            spot_lines.append(
                f"- **{s['subdir']}/{s['stem']}.xml** — {s['w']}x{s['h']}, {s['n_objs']} objs ({cls_str}). First: {fo_str}"
            )

    orph_xml_str = ", ".join(orphan_xml[:10]) + (f", … (+{len(orphan_xml)-10} more)" if len(orphan_xml) > 10 else "")
    orph_jpg_str = ", ".join(orphan_jpg[:10]) + (f", … (+{len(orphan_jpg)-10} more)" if len(orphan_jpg) > 10 else "")

    sub_xml_lines = "\n".join(f"| Annotations/{k[1]}/ | {v:,} |" for k, v in sub_counts.items() if k[0] == "xml")
    sub_jpg_lines = "\n".join(f"| JPEGImages/{k[1]}/ | {v:,} |" for k, v in sub_counts.items() if k[0] == "jpg")

    structural_md = f"""# Det-Fly — Structural Audit

**Generated:** {time.strftime('%Y-%m-%d')}
**Root:** `{DATA_ROOT}`

## Annotation format

Pascal VOC XML, one `.xml` per image. Single class: **`UAV`** (uppercase). Bbox in absolute pixel coordinates (`xmin`, `ymin`, `xmax`, `ymax`). Image dimensions embedded in `<size><width>...</width><height>...</height></size>`. No background metadata in XML.

## Subfolder layout

Det-Fly uses a two-level structure (`010/` + `020/`) inside both Annotations and JPEGImages, likely corresponding to separate flight collections.

| Path | File count |
|---|---|
{sub_xml_lines}
{sub_jpg_lines}

## File counts

| Item | Count |
|---|---|
| XML annotations | {len(xml_files):,} |
| JPG images | {len(jpg_files):,} |
| Paired (stem match across both subdirs) | {len(paired):,} |
| XMLs without matching JPG | {len(orphan_xml)} |
| JPGs without matching XML | {len(orphan_jpg)} |
| Failed during SharePoint download | {failed_n:,} |
| Paper-claimed count | >13,000 |

> **The download was partially truncated.** SharePoint failed on the last ~{failed_n:,} files in Annotations/020/ (ID range {failed_range}). JPEGImages co-truncated identically, so all extracted files form perfect pairs (zero orphans). The audit operates on **{len(paired):,} paired images = ~75% of the full Det-Fly release**.

## Orphan files (post-truncation)

- **XMLs without JPG ({len(orphan_xml)}):** {orph_xml_str if orphan_xml else "(none)"}
- **JPGs without XML ({len(orphan_jpg)}):** {orph_jpg_str if orphan_jpg else "(none)"}

## Class distribution (across all paired XMLs)

| Class | Object count |
|---|---|
""" + "\n".join(f"| `{k}` | {v:,} |" for k, v in class_counter.most_common()) + f"""

## Resolution distribution (top 15)

| Resolution | Image count |
|---|---|
{chr(10).join(res_lines)}

> Unique resolutions: {len(resolutions)}

## Spot-check — 10 random XML decodes (5 from each subdir)

{chr(10).join(spot_lines)}

## Parse errors

{('- ' + chr(10).join(parse_errors[:20])) if parse_errors else '- (none)'}

## Notes

- No background metadata in Pascal VOC XML — paper's "sky/urban/field/mountain" 25% claim is unverifiable from on-disk metadata alone.
- Single class (`UAV`); identical to TIB-Net's `uav` modulo case.
- 4K source (3840×2160) means bbox pixel counts are large in native units but small in proportion-of-frame.
"""
    STRUCT_MD.write_text(structural_md, encoding="utf-8")
    print(f"\n[structural] wrote {STRUCT_MD}")

    # ---------------------------------------------------------------- domain MD
    instance_total = sum(instances_per_image.values())
    dut_ref = {"median_px": 24, "pct_le20": 35.0}

    domain_md = f"""# Det-Fly — Domain-Fit Audit vs DUT Anti-UAV

**Generated:** {time.strftime('%Y-%m-%d')}
**Scope:** {len(paired):,} paired images, {total_drone_bboxes:,} drone bboxes
**DUT reference:** median bbox 24 px, 35% ≤20 px, native 1920×1080.

> **Scaling note.** Det-Fly's native resolution is 3840×2160 (4K — DJI Mavic2 capture).
> A drone that measures "60 px" in native Det-Fly resolution is the SAME proportion
> of the frame as a "30 px" drone in DUT (1080p). The scaled-to-1080p column converts
> Det-Fly bbox sizes into DUT-equivalent pixels so the small-drone-gap verdict is fair.

---

## 1. Resolution distribution (top 15)

| Resolution | Image count |
|---|---|
{chr(10).join(res_lines)}

## 2. Bbox-size distribution — NATIVE (min(w,h) in pixels at 4K)

| Bucket | Det-Fly count | Det-Fly % |
|---|---|---|
{fmt_hist_md_rows(size_hist['native'], SIZE_LABELS, tot)}

- median native bbox size: **{nat['median']:.1f} px** (mean {nat['mean']:.1f}, min {nat['min']:.1f}, max {nat['max']:.1f})
- ≤20 px (native, at 4K): **{pct_le20_native:.1f}%**

## 3. Bbox-size distribution — SCALED TO 1080p (the DUT-comparable metric)

For each bbox, size is multiplied by `1080 / native_height` so the resulting pixel value represents what the same drone would measure in a DUT-resolution frame.

| Bucket | Det-Fly count | Det-Fly % | DUT % (reference) |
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

- median bbox area: {area_st['median']:.3f}% of frame (mean {area_st['mean']:.3f}%)

## 6. Density (drone instances per image)

| Bucket | Image count | % of images |
|---|---|---|
{fmt_hist_md_rows(instances_per_image, INSTANCE_LABELS, instance_total)}

> Per-image drone count distribution. >1 means MULTI-DRONE coverage.

## 7. Background diversity

**Paper claim (unverified):** Det-Fly is collected with systematic coverage of four backgrounds — sky, urban, field, mountain — at approximately 25% each, plus three viewing angles (front 36.4% / top 32.5% / bottom 31.1%) and varied lighting.

**Audit verification:** The Pascal VOC XML format used by Det-Fly carries no background or scene-type tags — only filename, path, image size, and per-object class/bbox. The OneDrive download does not ship a metadata CSV/JSON either. Per-image background composition therefore **cannot be auto-verified** from the on-disk files.

To verify, you would need to (a) manually classify a random sample (e.g. 200 images) by visual inspection, or (b) train a lightweight scene classifier and apply it to the 10,001 images. Neither was done in this audit.

> **For the OBSTACLES axis claim**, you can treat the paper's 25% × 4 backgrounds as documented but unverified. Sample inspection before publication is advised if you want to claim quantitative background diversity in the merged training set.

---

## 8. Verdict

Det-Fly's drone class contains **{total_drone_bboxes:,} annotated drone bboxes** across **{len(paired):,} paired images** (75% of the paper's claimed >13,000 due to SharePoint truncation), MIT-licensed.

**Native-pixel framing (at 4K):** median bbox is **{nat['median']:.1f} px** (≤20 px share: **{pct_le20_native:.1f}%**) — at 4K these look medium-large, but they're small relative to frame.

**Scaled-1080p framing (the fair comparison):** median bbox is **{sc['median']:.1f} px** (≤20 px share: **{pct_le20_scaled:.1f}%**) versus DUT's **{dut_ref['median_px']} px** median / **{dut_ref['pct_le20']}% ≤20 px**.

**Det-Fly {"DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"} close the small-drone gap with DUT.**
Compared to DUT (median 24 px, 35% ≤20 px), Det-Fly has median **{sc['median']:.1f} px** scaled to 1080p and **{pct_le20_scaled:.1f}%** ≤20 px. Background diversity: paper claims ~25% each of sky/urban/field/mountain — **no per-image tags in XML, unverified by this audit**.

**Caveats for inclusion:**
1. Partial download: ~75% of the full dataset is on disk (10,001 of >13,000 pairs). Remaining ~3,270 files would need a re-download to recover.
2. 4K source — when training at 1280 or lower, expect heavy bilinear downscale; drone-pixel quality at training resolution will be substantially lower than native 4K suggests.
3. Background diversity claim is unverified — manual sample classification needed if the paper's "OBSTACLES axis" coverage is to be reported as confirmed.
4. Single class (`UAV`); single-instance per image is the default — if MULTI-DRONE coverage is reported above as zero, this dataset does NOT help that axis.
"""
    DOMAIN_MD.write_text(domain_md, encoding="utf-8")
    print(f"[domain] wrote {DOMAIN_MD}")
    print(f"[domain] wrote {DOMAIN_CSV}")

    # ---------------------------------------------------------------- verdict line
    decision = "DOES" if (sc['median'] <= 35 and pct_le20_scaled >= 25) else "DOES NOT"
    verdict_line = (
        f"VERDICT: Det-Fly {decision} close the small-drone gap with DUT. "
        f"Native median {nat['median']:.1f} px / {pct_le20_native:.1f} pct <=20 px (at 4K). "
        f"Scaled-1080p median {sc['median']:.1f} px / {pct_le20_scaled:.1f} pct <=20 px. "
        f"DUT reference: 24 px / 35 pct. "
        f"Background diversity (paper, unverified): 25 pct each sky/urban/field/mountain."
    )
    print()
    print("=" * 70)
    print(verdict_line)
    print("=" * 70)


if __name__ == "__main__":
    main()
