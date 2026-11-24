#!/usr/bin/env python3
"""
Anti-UAV (RGB only) -> YOLO detection set, for the SECOND cross-domain test.

Auto-detects the per-sequence layout, keeps ONLY the visible/RGB modality (drops
IR — out of scope), reads the JSON tracking labels (`exist` + `gt_rect` [x,y,w,h]),
and writes subsampled frames + YOLO labels (single class: drone). Builds data.yaml.

Anti-UAV JSON convention (per sequence):
    {"exist": [1,1,0,...], "gt_rect": [[x,y,w,h], [x,y,w,h], ...]}
RGB source is either <seq>/visible.mp4 (newer) or a folder of frames; the script
handles both. IR/thermal files (names containing 'ir'/'infrared'/'thermal') are
skipped.

Run on Colab/local after unzipping:
    pip install opencv-python
    python scripts/anti_uav_rgb_to_yolo.py --root /content/anti_uav_300 \
           --out datasets/anti_uav_rgb_yolo --every 10

--every N keeps 1 frame per N (video frames are correlated; N=10 gives a
manageable, less-redundant eval set). Use --every 1 to keep all.
"""
import argparse, json, os, glob
from pathlib import Path
import cv2

RGB_HINTS = ("visible", "rgb", "_v", "/v")
IR_HINTS  = ("infrared", "thermal", "_ir", "/ir")

def is_rgb(name):
    n = name.lower()
    return any(h in n for h in RGB_HINTS) and not any(h in n for h in IR_HINTS)

def find_pairs(root: Path):
    """Return list of (json_path, video_or_framedir) for RGB sequences."""
    pairs = []
    for jf in root.rglob("*.json"):
        n = jf.name.lower()
        if any(h in str(jf).lower() for h in IR_HINTS): continue
        if not (("rect" in _safe_keys(jf)) or is_rgb(n) or is_rgb(str(jf.parent))):
            # still accept generic label.json if a sibling visible video exists
            pass
        seq = jf.parent
        # candidate RGB media in the same folder
        vids = [p for p in seq.glob("*.mp4") if is_rgb(p.name) or is_rgb(str(p))]
        if not vids:
            vids = [p for p in seq.glob("*.mp4") if not any(h in p.name.lower() for h in IR_HINTS)]
        framedirs = [d for d in seq.iterdir() if d.is_dir() and is_rgb(d.name)]
        media = vids[0] if vids else (framedirs[0] if framedirs else None)
        if media is not None and _safe_keys(jf):
            pairs.append((jf, media))
    return pairs

def _safe_keys(jf):
    try: return set(json.load(open(jf)).keys())
    except Exception: return set()

def frames_from(media: Path):
    """Yield (idx, image) for a video file or a folder of frames."""
    if media.is_dir():
        imgs = sorted([p for p in media.glob("*") if p.suffix.lower() in (".jpg",".jpeg",".png")])
        for i, p in enumerate(imgs):
            im = cv2.imread(str(p))
            if im is not None: yield i, im
    else:
        cap = cv2.VideoCapture(str(media)); i = 0
        while True:
            ok, im = cap.read()
            if not ok: break
            yield i, im; i += 1
        cap.release()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="datasets/anti_uav_rgb_yolo")
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    root = Path(a.root); out = Path(a.out)
    (out/"images").mkdir(parents=True, exist_ok=True)
    (out/"labels").mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(root)
    print(f"Found {len(pairs)} RGB sequence(s).")
    if not pairs:
        print("!! No RGB sequences detected. Paste me the output of:")
        print("   find", root, "-maxdepth 3 | head -50")
        return

    kept = 0; seqs = 0
    for jf, media in pairs:
        try: lab = json.load(open(jf))
        except Exception: continue
        exist = lab.get("exist") or lab.get("Exist") or []
        rects = lab.get("gt_rect") or lab.get("gt_rects") or lab.get("rect") or []
        if not rects: continue
        seqs += 1; stem = jf.parent.name
        for idx, im in frames_from(media):
            if idx % a.every != 0: continue
            if idx >= len(rects): break
            ex = (exist[idx] if idx < len(exist) else 1)
            r = rects[idx]
            if not ex or not r or len(r) < 4: continue
            x, y, bw, bh = r[:4]
            H, W = im.shape[:2]
            if bw <= 0 or bh <= 0: continue
            cx = (x + bw/2)/W; cy = (y + bh/2)/H; nw = bw/W; nh = bh/H
            if not (0 < cx < 1 and 0 < cy < 1): continue
            name = f"{stem}_f{idx:06d}"
            cv2.imwrite(str(out/"images"/f"{name}.jpg"), im)
            with open(out/"labels"/f"{name}.txt", "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
            kept += 1
    (out/"data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images\nval: images\nnc: 1\nnames: ['drone']\n")
    print(f"Done. {seqs} sequences -> {kept} RGB frames at every={a.every}.")
    print(f"Wrote {out}/images, {out}/labels, {out}/data.yaml")

if __name__ == "__main__":
    main()
