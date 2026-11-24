#!/usr/bin/env python3
# Auto-generated from verifier_multiseed_colab.ipynb — standalone multi-seed runner.
# Run on Colab/GPU (A100): python scripts/verifier_multiseed.py
# Smoke-test first with EPOCHS=2 in the config section.


# # Verifier (ValCNN ResNet18) multi-seed — cross-domain bird suppression
# 
# **Reviewer P1 fix:** the verifier was single-seed. This retrains the ResNet18 drone-vs-bird verifier under seeds **{42, 123, 7}** and, for each seed, re-runs the **existing validated cross-domain bird-suppression methodology** (`valcnn_multisource_suppression.py` from the bundle) on the novel bird sources, plus an in-domain held-out check. Aggregates to mean ± std.
# 
# Config matches the verifier of record: ResNet18 (ImageNet-pretrained), final layer → single logit, BCE, 128px, ImageNet norm, Adam 1e-4. Training data and the suppression script come from `uav_birdrun_bundle.zip` (datasets/valcnn/train/{drone,bird}); CUB-200 and FBD-SV-2024 are downloaded exactly as the original multisource run did (kakitamedia anchor auto-skips — its source images are not in the bundle).
# 
# **One-click Run-all.** Keep an A100 runtime. ~45 min (3 short trainings + downloads). Set `EPOCHS = 2` at the top for a smoke test. The user runs this; not pre-run.

# ===== cell 1 =====
# ---- 1. Install ----
import os as _os; _os.system('pip install -q ultralytics imagehash')
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

# ===== cell 2 =====
# ---- 2. Config + locate bundle (prints FOUND/ABSENT for key inputs) ----
import os, glob, shutil, zipfile
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

DRIVE     = '/content/drive'
WORK      = Path('/content/uav_run')
BUNDLE    = 'uav_birdrun_bundle.zip'
DRIVE_OUT = Path(DRIVE)/'MyDrive'/'UAV_publication_2026'/'outputs'

SEEDS  = [42, 123, 7]
EPOCHS = 21          # <-- set to 2 for a smoke test, then back to 21
IMG    = 128
LR     = 1e-4
THRS   = [0.5, 0.837]

m = glob.glob(f'{DRIVE}/MyDrive/**/{BUNDLE}', recursive=True)
print(f"{'FOUND  ' if m else 'ABSENT '} {BUNDLE}", m[0] if m else '(upload it under MyDrive)')
assert m, f'{BUNDLE} not found under {DRIVE}/MyDrive'
BUNDLE_PATH = m[0]
print('CUB-200 and FBD-SV-2024 are downloaded at runtime (public mirrors).')

# ===== cell 3 =====
# ---- 3. Unzip bundle + PATCH the (truncated) suppression script ----
if WORK.exists(): shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with zipfile.ZipFile(BUNDLE_PATH) as z: z.extractall(WORK)
if not (WORK/'models').is_dir():
    subs=[d for d in WORK.iterdir() if d.is_dir() and (d/'models').is_dir()]
    if len(subs)==1:
        for n in os.listdir(subs[0]): shutil.move(str(subs[0]/n), str(WORK/n))
        subs[0].rmdir()
for rel in ['models/valcnn_resnet18_best.pt','models/yolo11s_combined_960_seed42_best.pt',
            'datasets/valcnn/train/drone','datasets/valcnn/train/bird',
            'datasets/valcnn/crossdomain_neg_raw','scripts/valcnn_multisource_suppression.py']:
    p=WORK/rel; print(f"{'FOUND  ' if p.exists() else 'ABSENT '} {rel}")
    assert p.exists(), f'bundle missing {rel}'

# the bundle's multisource script is truncated; apply the same patch the original run used
p = str(WORK/'scripts'/'valcnn_multisource_suppression.py')
src = open(p, encoding='utf-8').read()
marker = '            a, b = r["at_0_5"], r["at_0_837"]\n'
i = src.index(marker) + len(marker)
tail = '''            w.writerow([r["name"], r["n_images"], r["n_fp"], r["n_leaks"], r["n_clean"],
                        f"{a['suppression']:.4f}", f"{a['wilson_lo']:.4f}", f"{a['wilson_hi']:.4f}",
                        f"{b['suppression']:.4f}", f"{b['wilson_lo']:.4f}", f"{b['wilson_hi']:.4f}",
                        r["framing"]])
    print(f"[save] {OUT_TABLE}")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "image", "crop_file", "conf", "bird_overlap",
                    "best_iou_to_bird", "best_label", "min_hamming", "is_leak", "valcnn_score"])
        for r in results:
            for c in r["records"]:
                w.writerow([c["source"], c["image"], c["crop_file"], f"{c['conf']:.4f}",
                            int(c["bird_overlap"]), f"{c['best_iou_to_bird']:.4f}",
                            c["best_label"] or "", c.get("min_hamming", ""),
                            int(c.get("is_leak", False)), c.get("valcnn_score", "")])
    print(f"[save] {OUT_CSV}")
    print(f"\\n[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
'''
open(p, "w", encoding="utf-8").write(src[:i] + tail)
import py_compile; py_compile.compile(p, doraise=True); print('PATCHED + COMPILES CLEAN')

# ===== cell 4 =====
# ---- 4. Prepare CUB-200-2011 + FBD-SV-2024 (verbatim from the original multisource run) ----
import re, tarfile, subprocess, glob
import xml.etree.ElementTree as ET
from collections import defaultdict
import cv2
CUB_URL = "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz"
FBD_URL = "https://ndownloader.figshare.com/files/50113731"  # CC BY 4.0
def sh(c): print('  $',c); subprocess.run(c, shell=True, check=True)
CB = WORK/'datasets'/'crossdomain_birds'; CB.mkdir(parents=True, exist_ok=True)
cub_dir = CB/'CUB_200_2011'
if (cub_dir/'images.txt').exists() and (cub_dir/'images').is_dir():
    print('  CUB present')
else:
    tgz='/content/CUB_200_2011.tgz'
    if not os.path.exists(tgz): sh(f'wget -q --show-progress -O {tgz} {CUB_URL}')
    with tarfile.open(tgz) as t: t.extractall(CB)
    print('  CUB ready')
fbd_out = CB/'fbd_sv2024'/'images'; fbd_out.mkdir(parents=True, exist_ok=True)
if glob.glob(str(fbd_out/'*.jpg')):
    print('  FBD frames present:', len(glob.glob(str(fbd_out/'*.jpg'))))
else:
    z='/content/FBD-SV-2024.zip'
    if not os.path.exists(z): sh(f'wget -q --show-progress -O {z} {FBD_URL}')
    if not glob.glob('/content/**/labels', recursive=True): sh('cd /content && unzip -q -o FBD-SV-2024.zip')
    base=None
    for lab in glob.glob('/content/**/labels', recursive=True):
        if os.path.isdir(os.path.join(os.path.dirname(lab),'videos')): base=os.path.dirname(lab); break
    assert base, 'FBD base not found'
    byvid=defaultdict(list)
    for x in glob.glob(os.path.join(base,'labels','*','*.xml')):
        split=os.path.basename(os.path.dirname(x)); mm=re.match(r'(.+)_(\d+)$', os.path.basename(x)[:-4])
        if not mm: continue
        vid,fr=mm.group(1),int(mm.group(2))
        try: has=any((o.findtext('name') or '').strip().lower()=='bird' for o in ET.parse(x).getroot().findall('object'))
        except Exception: has=False
        if has: byvid[(split,vid)].append(fr)
    saved=0
    for (split,vid),frames in sorted(byvid.items()):
        frames.sort(); fr=frames[len(frames)//2]
        mp4=os.path.join(base,'videos',split,vid+'.mp4')
        if not os.path.exists(mp4): continue
        cap=cv2.VideoCapture(mp4); cap.set(cv2.CAP_PROP_POS_FRAMES,fr); ok,img=cap.read(); cap.release()
        if ok and img is not None:
            cv2.imwrite(str(fbd_out/f'{split}_{vid}_f{fr:06d}.jpg'), img); saved+=1
    print('  FBD frames:', saved)
print(f"{'FOUND  ' if (cub_dir/'images').is_dir() else 'ABSENT '} CUB images")
print(f"{'FOUND  ' if glob.glob(str(fbd_out/'*.jpg')) else 'ABSENT '} FBD frames")

# ===== cell 5 =====
# ---- 5. Per-seed: train ResNet18 verifier + in-domain check + cross-domain suppression ----
import random, numpy as np, json, csv, subprocess
import torch, torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, Subset

TRAIN_DIR = str(WORK/'datasets'/'valcnn'/'train')   # classes: ['bird','drone'] -> drone label = 1
norm = transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
train_tf = transforms.Compose([transforms.Resize((IMG,IMG)), transforms.RandomHorizontalFlip(),
                               transforms.ToTensor(), norm])
eval_tf  = transforms.Compose([transforms.Resize((IMG,IMG)), transforms.ToTensor(), norm])
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def parse_table():
    t = WORK/'outputs'/'valcnn_multisource_table.csv'; out={}
    if not t.exists(): return out
    import csv as _c
    for r in _c.reader(open(t)):
        if len(r)<9 or r[0] in ('source','name'): continue
        try: out[r[0]]={'n':int(r[4]),'s05':float(r[5]),'s837':float(r[8])}
        except Exception: pass
    return out

per_seed=[]
for seed in SEEDS:
    set_seed(seed)
    base = datasets.ImageFolder(TRAIN_DIR); assert base.classes==['bird','drone'], base.classes
    n=len(base); idx=list(range(n)); random.Random(seed).shuffle(idx); nv=max(1,int(0.15*n)); vset=set(idx[:nv])
    tr_full=datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    ev_full=datasets.ImageFolder(TRAIN_DIR, transform=eval_tf)
    tr=Subset(tr_full,[i for i in idx if i not in vset]); va=Subset(ev_full,[i for i in idx if i in vset])
    trl=DataLoader(tr,batch_size=32,shuffle=True,num_workers=2); val=DataLoader(va,batch_size=64,num_workers=2)
    model=models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc=nn.Linear(model.fc.in_features,1); model=model.to(dev)
    opt=torch.optim.Adam(model.parameters(),lr=LR); crit=nn.BCEWithLogitsLoss()
    best=None; best_vl=1e9; bad=0
    for ep in range(EPOCHS):
        model.train()
        for x,y in trl:
            x=x.to(dev); y=y.float().unsqueeze(1).to(dev)
            opt.zero_grad(); crit(model(x),y).backward(); opt.step()
        model.eval(); vl=0; nb=0
        with torch.no_grad():
            for x,y in val:
                vl+=crit(model(x.to(dev)), y.float().unsqueeze(1).to(dev)).item(); nb+=1
        vl/=max(1,nb)
        if vl<best_vl-1e-4: best_vl=vl; best={k:v.cpu().clone() for k,v in model.state_dict().items()}; bad=0
        else: bad+=1
        if bad>=5: break
    model.load_state_dict(best); model.eval()
    sc=[]; lb=[]
    with torch.no_grad():
        for x,y in val:
            p=torch.sigmoid(model(x.to(dev))).squeeze(1).cpu().numpy(); sc+=list(p); lb+=list(y.numpy())
    sc=np.array(sc); lb=np.array(lb); indom={}
    for thr in THRS:
        dret=float((sc[lb==1]>=thr).mean()) if (lb==1).any() else float('nan')
        bsup=float((sc[lb==0]< thr).mean()) if (lb==0).any() else float('nan')
        indom[str(thr)]={'drone_retention':round(100*dret,2),'bird_suppression':round(100*bsup,2)}
    (WORK/'models').mkdir(exist_ok=True)
    torch.save(model.state_dict(), WORK/'models'/f'valcnn_seed{seed}.pt')
    torch.save(model.state_dict(), WORK/'models'/'valcnn_resnet18_best.pt')
    env=dict(os.environ, UAV_ROOT=str(WORK))
    r=subprocess.run(['python', str(WORK/'scripts'/'valcnn_multisource_suppression.py')],
                     cwd=str(WORK), env=env, capture_output=True, text=True)
    print(f'--- seed {seed} suppression run ---'); print(r.stdout[-1200:])
    if r.returncode!=0: print('STDERR', r.stderr[-1000:])
    tbl=parse_table()
    per_seed.append({'seed':seed,'in_domain':indom,'cub200':tbl.get('cub200'),'fbd_sv2024':tbl.get('fbd_sv2024')})
    print(f"[seed {seed}] in-domain@0.5 ret={indom['0.5']['drone_retention']}% supp={indom['0.5']['bird_suppression']}%  CUB={tbl.get('cub200')}  FBD={tbl.get('fbd_sv2024')}")
print('\nall seeds done')

# ===== cell 6 =====
# ---- 6. Aggregate mean ± std and write outputs/verifier_multiseed_summary.{md,csv,json} ----
import statistics as st, json, csv
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
def ms(xs):
    xs=[x for x in xs if x is not None]
    if not xs: return (float('nan'),0.0,0)
    return (st.mean(xs), st.stdev(xs) if len(xs)>1 else 0.0, len(xs))
seeds=[p['seed'] for p in per_seed]
ind_ret=[p['in_domain']['0.5']['drone_retention'] for p in per_seed]
ind_sup=[p['in_domain']['0.5']['bird_suppression'] for p in per_seed]
cub=[p['cub200']['s05']*100 if p['cub200'] else None for p in per_seed]
fbd=[p['fbd_sv2024']['s05']*100 if p['fbd_sv2024'] else None for p in per_seed]
cub_n=next((p['cub200']['n'] for p in per_seed if p['cub200']), None)
fbd_n=next((p['fbd_sv2024']['n'] for p in per_seed if p['fbd_sv2024']), None)
rows=[('In-domain drone retention @0.5 (%)', ms(ind_ret), None),
      ('In-domain bird suppression @0.5 (%)', ms(ind_sup), None),
      ('CUB-200 suppression @0.5 (%)', ms(cub), cub_n),
      ('FBD-SV-2024 suppression @0.5 (%)', ms(fbd), fbd_n)]
summary={'seeds':seeds,'per_seed':per_seed,'aggregate':{}}
for name,(m,s,k),n in rows: summary['aggregate'][name]={'mean':round(m,2),'std':round(s,2),'n_seeds':k,'n_samples':n}
(DRIVE_OUT/'verifier_multiseed_summary.json').write_text(json.dumps(summary,indent=2))
with open(DRIVE_OUT/'verifier_multiseed_summary.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['metric','mean','std','n_seeds','n_samples'])
    for name,(m,s,k),n in rows: w.writerow([name,round(m,2),round(s,2),k,n])
md=[f'# Verifier multi-seed summary (seeds {seeds})','','| Metric | mean ± std | n |','|---|---|---|']
for name,(m,s,k),n in rows: md.append(f"| {name} | {m:.1f} ± {s:.1f} | {'' if n is None else n} |")
md+=['', f'Cross-domain bird suppression now carries seed error bars; CUB-200 (n={cub_n}) is the solid measurement, FBD-SV-2024 (n={fbd_n}) is directional. kakitamedia anchor auto-skips (source images not in bundle).']
(DRIVE_OUT/'verifier_multiseed_summary.md').write_text('\n'.join(md))
print('\n'.join(md)); print('\nWrote ->', DRIVE_OUT/'verifier_multiseed_summary.{md,csv,json}')
