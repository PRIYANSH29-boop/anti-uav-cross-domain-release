#!/usr/bin/env python3
# Auto-generated from classifier_multiseed_colab.ipynb — standalone multi-seed runner.
# Run on Colab/GPU (A100): python scripts/classifier_multiseed.py
# Smoke-test first with EPOCHS=2 in the config section.


# # Classifier (EfficientNetB0) multi-seed — fixed/rotary type, balanced accuracy
# 
# **Reviewer P1 fix:** the type classifier was single-seed. This retrains it under seeds **{42, 123, 7}** with the exact config of record and reports in-domain balanced accuracy as mean ± std, plus cross-domain per-class recall if the novel sets are available.
# 
# Config (matches `efficientnetb0_retrain_v2`): EfficientNet-B0 (ImageNet DEFAULT), head Dropout0.3 → Linear(·,256) → ReLU → Dropout0.2 → Linear(256,3) (trains on fixed_wing/rotary_wing, 3rd "unknown" head untrained), FocalLoss(γ=2) with inverse-frequency class weights, AdamW lr 1e-4 wd 1e-4, cosine schedule, WeightedRandomSampler, 224px. Training data: `drone_thesis/drone_type_crops.zip` (train/val/test/{fixed_wing,rotary_wing}).
# 
# **Cross-domain note:** the novel type sets (Chongqing fixed-wing, Halmstad-V rotary-wing) are auto-searched; if not found, set `CROSSDOMAIN_DIR` in Cell 2 to a folder containing `fixed_wing/` and/or `rotary_wing/` subfolders. If absent, the notebook still delivers the multi-seed in-domain balanced accuracy (the core fix).
# 
# **One-click Run-all.** A100 runtime, ~30–40 min (3 trainings of 25 epochs). Set `EPOCHS = 2` for a smoke test. The user runs this; not pre-run.

# ===== cell 1 =====
# ---- 1. Install ----
import os as _os; _os.system('pip install -q scikit-learn')
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')

# ===== cell 2 =====
# ---- 2. Config + locate data (prints FOUND/ABSENT) ----
import os, glob, shutil
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')

DRIVE     = '/content/drive'
ZIP_PATH  = f'{DRIVE}/MyDrive/drone_thesis/drone_type_crops.zip'
DRIVE_OUT = Path(DRIVE)/'MyDrive'/'UAV_publication_2026'/'outputs'

SEEDS  = [42, 123, 7]
EPOCHS = 25          # <-- set to 2 for a smoke test, then back to 25
IMG    = 224

# Optional manual override: a folder containing fixed_wing/ and/or rotary_wing/ subfolders of novel crops.
CROSSDOMAIN_DIR = None   # e.g. '/content/drive/MyDrive/.../crossdomain_type'

print(f"{'FOUND  ' if os.path.exists(ZIP_PATH) else 'ABSENT '} {ZIP_PATH}")
assert os.path.exists(ZIP_PATH), 'drone_type_crops.zip not found; upload to MyDrive/drone_thesis/'

# auto-search for a cross-domain type set if not provided
def has_type_subdirs(d):
    return os.path.isdir(os.path.join(d,'fixed_wing')) or os.path.isdir(os.path.join(d,'rotary_wing'))
if CROSSDOMAIN_DIR is None:
    cands=[]
    for pat in ['*hongqing*','*almstad*','*crossdomain*type*','*type*test*','*novel*type*']:
        cands += glob.glob(f'{DRIVE}/MyDrive/**/{pat}', recursive=True)
    cands=[c for c in cands if os.path.isdir(c) and has_type_subdirs(c)]
    CROSSDOMAIN_DIR = cands[0] if cands else None
print(f"{'FOUND  ' if (CROSSDOMAIN_DIR and has_type_subdirs(CROSSDOMAIN_DIR)) else 'ABSENT '} cross-domain type dir:", CROSSDOMAIN_DIR)

# ===== cell 3 =====
# ---- 3. Unzip + dataset/transform defs (verbatim config) ----
import random
from pathlib import Path
from PIL import Image
import torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset

os.makedirs('/content/datasets', exist_ok=True)
os.system(f'unzip -q -o "{ZIP_PATH}" -d /content/datasets/')
DATA_ROOT='/content/datasets'
for c in ['/content/datasets/drone_type_crops','/content/datasets']:
    if os.path.exists(f'{c}/train/fixed_wing'): DATA_ROOT=c; break
print('DATA_ROOT:', DATA_ROOT)
for sp in ['train','val','test']:
    for cls in ['fixed_wing','rotary_wing']:
        d=f'{DATA_ROOT}/{sp}/{cls}'; n=len(glob.glob(d+'/*.*')) if os.path.isdir(d) else 0
        print(f"  {sp}/{cls}: {n}")

PIPELINE_CLASSES=['fixed_wing','rotary_wing','unknown']
TRAINING_CLASSES=['fixed_wing','rotary_wing']
TRAIN_TO_PIPELINE_IDX={0:0,1:1}

class CropDataset(Dataset):
    def __init__(self, root, split, transform=None):
        self.transform=transform; self.samples=[]
        for ci,cls in enumerate(TRAINING_CLASSES):
            d=Path(root)/split/cls
            if not d.exists(): continue
            for f in d.glob('*.*'):
                if f.suffix.lower() in ['.jpg','.jpeg','.png']:
                    self.samples.append((f, TRAIN_TO_PIPELINE_IDX[ci]))
        random.shuffle(self.samples)
    def __len__(self): return len(self.samples)
    def __getitem__(self,i):
        p,l=self.samples[i]; img=Image.open(p).convert('RGB')
        if self.transform: img=self.transform(img)
        return img,l

NORM=transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
TRAIN_TFM=transforms.Compose([transforms.Resize((240,240)),transforms.RandomResizedCrop(224,scale=(0.7,1.0)),
    transforms.RandomHorizontalFlip(),transforms.ColorJitter(0.2,0.2,0.2),transforms.RandomRotation(15),
    transforms.ToTensor(),NORM])
EVAL_TFM=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),NORM])

class FocalLoss(nn.Module):
    def __init__(self,gamma=2.0,weight=None): super().__init__(); self.gamma=gamma; self.weight=weight
    def forward(self,logits,targets):
        ce=F.cross_entropy(logits,targets,weight=self.weight,reduction='none')
        p=torch.exp(-ce); return (((1-p)**self.gamma)*ce).mean()
print('defs ready')

# ===== cell 4 =====
# ---- 4. Per-seed: train EfficientNetB0 + in-domain balanced acc + cross-domain recall ----
import numpy as np, json
import torch
from collections import Counter
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.metrics import balanced_accuracy_score, recall_score
dev='cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def build_model():
    m=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    inf=m.classifier[1].in_features
    m.classifier=nn.Sequential(nn.Dropout(0.3,inplace=True), nn.Linear(inf,256), nn.ReLU(),
                               nn.Dropout(0.2), nn.Linear(256,len(PIPELINE_CLASSES)))
    return m.to(dev)

def eval_dir(model, d):
    # returns (labels, preds) over fixed_wing/rotary_wing subfolders of d
    ds=CropDataset(d, '', EVAL_TFM)  # split='' -> root/''/cls; adjust below
    return ds

def eval_split(model, root, split):
    ds=CropDataset(root, split, EVAL_TFM)
    if len(ds)==0: return None
    dl=DataLoader(ds,batch_size=64,num_workers=2); P=[]; L=[]
    model.eval()
    with torch.no_grad():
        for x,y in dl:
            o=model(x.to(dev)); P+=o.argmax(1).cpu().tolist(); L+=list(y.numpy())
    return np.array(L), np.array(P)

per_seed=[]
for seed in SEEDS:
    set_seed(seed)
    tr=CropDataset(DATA_ROOT,'train',TRAIN_TFM)
    labels=[l for _,l in tr.samples]; cc=Counter(labels)
    w=[1.0/cc[l] for l in labels]
    sampler=WeightedRandomSampler(w, num_samples=len(w), replacement=True)
    trl=DataLoader(tr,batch_size=32,sampler=sampler,num_workers=2)
    model=build_model()
    cw=[]
    tot=sum(cc.values())
    for i in range(3): cw.append(tot/(2*cc[i]) if (i in cc and cc[i]>0) else 0.0)
    crit=FocalLoss(2.0, torch.tensor(cw,dtype=torch.float32).to(dev))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=1e-6)
    valL=eval_split  # alias
    best=None; best_ba=-1
    for ep in range(EPOCHS):
        model.train()
        for x,y in trl:
            opt.zero_grad(); crit(model(x.to(dev)), y.to(dev)).backward(); opt.step()
        sch.step()
        r=valL(model,DATA_ROOT,'val')
        ba=balanced_accuracy_score(r[0],r[1]) if r is not None else 0.0
        if ba>best_ba: best_ba=ba; best={k:v.cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    # in-domain test balanced accuracy
    rt=valL(model,DATA_ROOT,'test')
    ind_ba=float(balanced_accuracy_score(rt[0],rt[1])) if rt is not None else float('nan')
    # cross-domain per-class recall (if dir present)
    cd={'fixed_wing':None,'rotary_wing':None}
    if CROSSDOMAIN_DIR and (os.path.isdir(os.path.join(CROSSDOMAIN_DIR,'fixed_wing')) or os.path.isdir(os.path.join(CROSSDOMAIN_DIR,'rotary_wing'))):
        rc=valL(model, CROSSDOMAIN_DIR, '')   # root/''/cls -> root/cls
        if rc is not None and len(rc[0]):
            for ci,name in enumerate(['fixed_wing','rotary_wing']):
                if (rc[0]==ci).any():
                    cd[name]=round(100*float(recall_score(rc[0],rc[1],labels=[ci],average='macro',zero_division=0)),2)
    per_seed.append({'seed':seed,'in_domain_balanced_acc':round(100*ind_ba,2),
                     'crossdomain_fixed_recall':cd['fixed_wing'],'crossdomain_rotary_recall':cd['rotary_wing']})
    print(f"[seed {seed}] in-domain balanced acc={round(100*ind_ba,2)}%  FW={cd['fixed_wing']}  RW={cd['rotary_wing']}")
print('\nall seeds done')

# ===== cell 5 =====
# ---- 5. Aggregate mean ± std -> outputs/classifier_multiseed_summary.{md,csv,json} ----
import statistics as st, json, csv
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
def ms(xs):
    xs=[x for x in xs if x is not None]
    if not xs: return (float('nan'),0.0,0)
    return (st.mean(xs), st.stdev(xs) if len(xs)>1 else 0.0, len(xs))
seeds=[p['seed'] for p in per_seed]
rows=[('In-domain balanced accuracy (%)', ms([p['in_domain_balanced_acc'] for p in per_seed])),
      ('Cross-domain fixed-wing recall (%)', ms([p['crossdomain_fixed_recall'] for p in per_seed])),
      ('Cross-domain rotary-wing recall (%)', ms([p['crossdomain_rotary_recall'] for p in per_seed]))]
summary={'seeds':seeds,'per_seed':per_seed,'aggregate':{}}
for name,(m,s,k) in rows: summary['aggregate'][name]={'mean':round(m,2),'std':round(s,2),'n_seeds':k}
(DRIVE_OUT/'classifier_multiseed_summary.json').write_text(json.dumps(summary,indent=2))
with open(DRIVE_OUT/'classifier_multiseed_summary.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['metric','mean','std','n_seeds'])
    for name,(m,s,k) in rows: w.writerow([name,round(m,2),round(s,2),k])
md=[f'# Classifier multi-seed summary (seeds {seeds})','','| Metric | mean ± std | n_seeds |','|---|---|---|']
for name,(m,s,k) in rows:
    val = f'{m:.1f} ± {s:.1f}' if k>0 else 'n/a (cross-domain set not found)'
    md.append(f"| {name} | {val} | {k} |")
md+=['', 'In-domain balanced accuracy now carries seed error bars. Cross-domain per-class recall is reported when the novel type set (Chongqing fixed-wing / Halmstad-V rotary-wing) is provided via CROSSDOMAIN_DIR.']
(DRIVE_OUT/'classifier_multiseed_summary.md').write_text('\n'.join(md))
print('\n'.join(md)); print('\nWrote ->', DRIVE_OUT/'classifier_multiseed_summary.{md,csv,json}')
