"""
Fig. 6 — Verifier threshold sensitivity: drone retention vs bird-suppression
across the operating threshold, 0.30-0.95 (reviewer gap D1).

Pure ValCNN inference (NO YOLO, NO re-harvest): re-scores crops already on disk.
Needs torch+torchvision. Run on Colab/GPU or any box with torch installed
(the Cowork sandbox cannot fit torch, which is why this ships as a script).

  UAV_ROOT=/content/drive/MyDrive/UAV_Project python scripts/make_fig6_threshold_sweep.py

Reads:
  models/valcnn_resnet18_best.pt
  datasets/valcnn/<DRONE_DIR>/    -> retention  (use a HELD-OUT/cross-source drone
                                     set, NOT train/drone, or the curve is circular)
  datasets/valcnn/<BIRD_DIRS>/    -> suppression (cross-domain bird sources)
Writes:
  figures/fig6_threshold_sweep.png
  outputs/valcnn_threshold_sweep.csv
"""
import os, csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(os.environ.get("UAV_ROOT", str(Path(__file__).resolve().parents[1])))
VALCNN_PT = ROOT / "models" / "valcnn_resnet18_best.pt"
INPUT, BATCH = 128, 64
THRS = np.round(np.arange(0.30, 0.951, 0.025), 3)
OP_POINTS = [0.50, 0.837]   # operating + reported-alongside thresholds

# >>> EDIT THESE to your held-out crop dirs. Retention MUST use held-out/novel
#     drones (e.g. the 4,541 cross-source crops), never train/drone. <<<
DRONE_DIR = ROOT / "datasets" / "valcnn" / "crossdomain_pos_raw"   # held-out drones
BIRD_DIRS = {                                                       # cross-domain birds
    "CUB-200":     ROOT / "datasets" / "valcnn" / "multisource_neg_raw" / "cub200",
    "FBD-SV-2024": ROOT / "datasets" / "valcnn" / "multisource_neg_raw" / "fbd",
    "kakitamedia": ROOT / "datasets" / "valcnn" / "crossdomain_neg_raw",
}

tf = transforms.Compose([
    transforms.Resize((INPUT, INPUT)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

def make_valcnn():
    m = models.resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, 1); return m

def load_model():
    m = make_valcnn(); ck = torch.load(VALCNN_PT, map_location="cpu")
    sd = ck.get("model_state", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
    m.load_state_dict(sd); m.eval(); return m

@torch.no_grad()
def score_dir(m, d):
    d = Path(d); imgs = [p for p in d.rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"}]
    out = []
    for i in range(0, len(imgs), BATCH):
        bt = []
        for p in imgs[i:i+BATCH]:
            try: bt.append(tf(Image.open(p).convert("RGB")))
            except Exception: pass
        if bt: out += torch.sigmoid(m(torch.stack(bt)).squeeze(1)).tolist()
    return np.array(out, dtype=np.float32)

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (c-h, c+h)

def main():
    m = load_model()
    ds = score_dir(m, DRONE_DIR)
    birds = {k: score_dir(m, v) for k, v in BIRD_DIRS.items() if Path(v).exists()}
    rows, fig = [], plt.figure(figsize=(3.5, 2.7), dpi=300); ax = fig.gca()

    ret = np.array([(ds >= t).mean() for t in THRS]) if len(ds) else np.full(len(THRS), np.nan)
    ax.plot(THRS, ret*100, "-o", ms=2.5, lw=1.3, color="#1a1a1a", label=f"drone retention (n={len(ds)})")
    for t in THRS:
        k = int((ds >= t).sum()); lo, hi = wilson(k, len(ds))
        rows.append(["drone_retention", f"{t:.3f}", len(ds), k, f"{100*k/max(len(ds),1):.2f}", f"{100*lo:.2f}", f"{100*hi:.2f}"])

    styles = ["-s", "-^", "-d"]; greys = ["#555555", "#888888", "#aaaaaa"]
    for (name, sc), st, gc in zip(birds.items(), styles, greys):
        supp = np.array([(sc < t).mean() for t in THRS])
        ax.plot(THRS, supp*100, st, ms=2.5, lw=1.1, color=gc, label=f"{name} supp. (n={len(sc)})")
        for t in THRS:
            k = int((sc < t).sum()); lo, hi = wilson(k, len(sc))
            rows.append([f"supp_{name}", f"{t:.3f}", len(sc), k, f"{100*k/max(len(sc),1):.2f}", f"{100*lo:.2f}", f"{100*hi:.2f}"])

    for op in OP_POINTS:
        ax.axvline(op, color="#cccccc", lw=0.8, ls="--", zorder=0)
        ax.text(op, 2, f"{op}", fontsize=5.5, ha="center", color="#777777")
    ax.set_xlabel("verifier threshold", fontsize=8)
    ax.set_ylabel("rate (%)", fontsize=8)
    ax.set_ylim(0, 102); ax.tick_params(labelsize=7)
    ax.legend(fontsize=5.4, loc="center left", frameon=False)
    fig.tight_layout(pad=0.3)
    (ROOT/"figures").mkdir(exist_ok=True); (ROOT/"outputs").mkdir(exist_ok=True)
    fig.savefig(ROOT/"figures"/"fig6_threshold_sweep.png", bbox_inches="tight")
    with open(ROOT/"outputs"/"valcnn_threshold_sweep.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["curve","threshold","n","k","rate_pct","wilson_lo","wilson_hi"]); w.writerows(rows)
    print("wrote figures/fig6_threshold_sweep.png and outputs/valcnn_threshold_sweep.csv")

if __name__ == "__main__":
    main()
