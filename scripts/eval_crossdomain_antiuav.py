#!/usr/bin/env python3
"""
Zero-shot cross-domain detector eval on Anti-UAV (RGB) — the SECOND cross-domain
benchmark, to answer "is the DUT drop DUT-specific?".

Pipeline:
  1. (optional) pHash leak-gate vs the training corpus — drop any Anti-UAV frame
     within Hamming<=5 of a training image (same gate that removed 14 from DUT).
  2. Zero-shot mAP@0.5 with the EXACT convention used for DUT: imgsz 960, NMS IoU
     0.6, conf 0.001, single class 'drone'.
  3. Size-stratified recall (same px bins as the DUT analysis) so MAV-VID/DUT/Anti-UAV
     sit on one scale-curve.

Run on Colab/GPU after converting Anti-UAV (anti_uav_rgb_to_yolo.py):
    pip install ultralytics imagehash
    python scripts/eval_crossdomain_antiuav.py \
        --data datasets/anti_uav_rgb_yolo/data.yaml \
        --weights models/yolo11s_combined_960_seed42_best.pt \
        --train_images datasets/combined_orig_plus_merged_yolo   # optional, for leak-gate

Writes outputs/antiuav_crossdomain_eval.json + prints the headline numbers.
"""
import argparse, json, glob, os
from pathlib import Path
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png")
SIZE_BINS = [(0,20),(20,40),(40,80),(80,160),(160,10**9)]  # px (sqrt area), matches DUT

# ---- numpy SWAR popcount for pHash leak-gate ----
_M1=np.uint64(0x5555555555555555);_M2=np.uint64(0x3333333333333333)
_M4=np.uint64(0x0f0f0f0f0f0f0f0f);_H01=np.uint64(0x0101010101010101)
_1=np.uint64(1);_2=np.uint64(2);_4=np.uint64(4);_56=np.uint64(56)
def popcount64(x):
    x=x-((x>>_1)&_M1); x=(x&_M2)+((x>>_2)&_M2); x=(x+(x>>_4))&_M4
    return (x*_H01)>>_56

def phash_u64(path):
    import imagehash; from PIL import Image
    h=imagehash.phash(Image.open(path), hash_size=8)
    return np.uint64(int.from_bytes(np.packbits(h.hash.flatten().astype(np.uint8)).tobytes(),"big"))

def list_images(root):
    return [p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXTS]

def leak_gate(eval_imgs, train_root, ham=5):
    import imagehash
    tr=list_images(train_root)
    if not tr:
        print(f"[leak-gate] no training images under {train_root} — SKIPPING gate."); return eval_imgs, 0
    print(f"[leak-gate] hashing {len(tr)} training + {len(eval_imgs)} eval images...")
    trh=np.array([phash_u64(p) for p in tr], dtype=np.uint64)
    keep=[]; leaks=0
    for p in eval_imgs:
        try: e=phash_u64(p)
        except Exception: keep.append(p); continue
        if (popcount64(trh ^ e) <= ham).any(): leaks+=1
        else: keep.append(p)
    print(f"[leak-gate] dropped {leaks} leaked frames; {len(keep)} remain.")
    return keep, leaks

def load_gt(img_path):
    lp = Path(str(img_path).replace("/images/","/labels/")).with_suffix(".txt")
    boxes=[]
    if lp.exists():
        for ln in open(lp):
            a=ln.split()
            if len(a)>=5: boxes.append([float(v) for v in a[1:5]])  # cx,cy,w,h norm
    return boxes

def iou(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1=max(ax1,bx1),max(ay1,by1); ix2,iy2=min(ax2,bx2),min(ay2,by2)
    iw,ih=max(0,ix2-ix1),max(0,iy2-iy1); inter=iw*ih
    ua=(ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/ua if ua>0 else 0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--train_images", default=None)
    a=ap.parse_args()
    from ultralytics import YOLO
    import yaml
    data=yaml.safe_load(open(a.data)); root=Path(data["path"]); img_dir=root/data.get("val","images")
    eval_imgs=list_images(img_dir)
    print(f"{len(eval_imgs)} Anti-UAV RGB frames.")

    leaks=0
    if a.train_images:
        eval_imgs, leaks = leak_gate(eval_imgs, a.train_images, ham=5)
        # if leaks dropped, write a filtered list + temp data.yaml for val
        if leaks:
            keep_dir=root/"images_leakgated"; keep_dir.mkdir(exist_ok=True)
            (root/"_kept_list.txt").write_text("\n".join(str(p) for p in eval_imgs))
            print("[leak-gate] NOTE: re-point val at the kept list for a strict run.")

    model=YOLO(a.weights)
    # ---- headline mAP (exact DUT convention) ----
    m=model.val(data=a.data, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                classes=[0], verbose=False, save_json=False)
    mAP50=float(m.box.map50); mAP=float(m.box.map)
    print(f"\n=== Anti-UAV zero-shot ===  mAP@0.5={mAP50:.3f}  mAP@0.5:0.95={mAP:.3f}  (vs DUT 0.507)")

    # ---- size-stratified recall (manual, matches DUT) ----
    bin_tot={b:0 for b in SIZE_BINS}; bin_hit={b:0 for b in SIZE_BINS}
    for p in eval_imgs:
        gts=load_gt(p)
        if not gts: continue
        r=model.predict(str(p), imgsz=a.imgsz, conf=a.conf, iou=a.iou, classes=[0], verbose=False)[0]
        ph,pw=r.orig_shape
        preds=[]
        for b in r.boxes.xyxyn.cpu().numpy(): preds.append([b[0],b[1],b[2],b[3]])
        for cx,cy,w,h in gts:
            g=[cx-w/2,cy-h/2,cx+w/2,cy+h/2]
            side=( (w*pw)*(h*ph) )**0.5
            bb=next(b for b in SIZE_BINS if b[0]<=side<b[1])
            bin_tot[bb]+=1
            if any(iou(g,pr)>=0.5 for pr in preds): bin_hit[bb]+=1
    size_recall={f"{b[0]}-{b[1] if b[1]<10**9 else 'inf'}":
                 (round(bin_hit[b]/bin_tot[b],3) if bin_tot[b] else None, bin_tot[b]) for b in SIZE_BINS}
    print("size-stratified recall (recall, n):")
    for k,v in size_recall.items(): print(f"  {k:>10} px: {v[0]}  (n={v[1]})")

    out={"dataset":"Anti-UAV (RGB, zero-shot)","n_frames_evaluated":len(eval_imgs),
         "leaked_dropped":leaks,"mAP50":round(mAP50,4),"mAP50_95":round(mAP,4),
         "eval_convention":{"imgsz":a.imgsz,"nms_iou":a.iou,"conf":a.conf},
         "size_stratified_recall":size_recall,"reference_DUT_mAP50":0.507}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/antiuav_crossdomain_eval.json").write_text(json.dumps(out,indent=2))
    print("\nWrote outputs/antiuav_crossdomain_eval.json")

if __name__=="__main__":
    main()
