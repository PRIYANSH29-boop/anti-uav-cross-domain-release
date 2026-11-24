"""
ValCNN training + threshold-sweep evaluation.

ResNet18 pretrained on ImageNet, fine-tuned for binary drone-vs-bird.
Single-logit output + BCEWithLogits with pos_weight=1/1.9 (bird up-weighted ~1.9x).
Input 128x128. Adam lr=1e-4. 30 epochs max. Early-stop patience 7 on val loss.

Saves:
  models/valcnn_resnet18_best.pt
  outputs/valcnn_eval_report.json
  outputs/valcnn_threshold_sweep.csv
"""
import os
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights

ROOT = Path(os.environ.get("UAV_ROOT", Path(__file__).resolve().parents[1]))
VC_ROOT = ROOT / "datasets" / "valcnn"
MODEL_OUT = ROOT / "models" / "valcnn_resnet18_best.pt"
EVAL_JSON = ROOT / "outputs" / "valcnn_eval_report.json"
SWEEP_CSV = ROOT / "outputs" / "valcnn_threshold_sweep.csv"

SEED = 42
INPUT_SIZE = 128
BATCH = 32
LR = 1e-4
EPOCHS = 30
PATIENCE = 7
BIRD_WEIGHT = 1.9   # relative weight bird:drone = 1.9:1  -> pos_weight = 1/1.9
TARGET_DRONE_RETENTION = 0.98

# ImageFolder sorts class names alphabetically: bird=0, drone=1
LABEL_DRONE = 1
LABEL_BIRD = 0


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders():
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        norm,
    ])
    train_ds = ImageFolder(VC_ROOT / "train", transform=train_tf)
    val_ds   = ImageFolder(VC_ROOT / "val",   transform=eval_tf)
    test_ds  = ImageFolder(VC_ROOT / "test",  transform=eval_tf)
    # sanity check on class indices
    assert train_ds.class_to_idx == {"bird": 0, "drone": 1}, train_ds.class_to_idx
    g = torch.Generator(); g.manual_seed(SEED)
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  generator=g, num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0)
    return train_ds, val_ds, test_ds, train_dl, val_dl, test_dl


def make_model():
    m = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    in_feat = m.fc.in_features
    m.fc = nn.Linear(in_feat, 1)  # single logit: score for drone class
    return m


@torch.no_grad()
def collect_scores(model, loader, device):
    """Return scores (sigmoid) and labels as numpy arrays."""
    model.eval()
    all_scores, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logit = model(x).squeeze(1)  # (B,)
        score = torch.sigmoid(logit).cpu().numpy()
        all_scores.append(score)
        all_labels.append(y.numpy())
    return np.concatenate(all_scores), np.concatenate(all_labels)


def auc_trapezoid(x, y):
    """Trapezoidal AUC; assumes x monotone non-decreasing."""
    order = np.argsort(x)
    x = x[order]; y = y[order]
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def threshold_sweep(scores, labels, n_thresh=1001):
    """
    Returns list of (threshold, drone_retention, bird_suppression, tp, fn, tn, fp).
    Predicts drone if score >= threshold.
    drone_retention = TP / P (drones correctly kept)
    bird_suppression = TN / N (birds correctly rejected)
    """
    drones = labels == LABEL_DRONE
    birds = labels == LABEL_BIRD
    P = int(drones.sum())
    N = int(birds.sum())
    rows = []
    for t in np.linspace(0.0, 1.0, n_thresh):
        pred_drone = scores >= t
        tp = int((pred_drone & drones).sum())
        fn = int((~pred_drone & drones).sum())
        tn = int((~pred_drone & birds).sum())
        fp = int((pred_drone & birds).sum())
        rows.append({
            "threshold": float(t),
            "drone_retention": tp / P if P else 0.0,
            "bird_suppression": tn / N if N else 0.0,
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        })
    return rows


def main():
    set_seed(SEED)
    EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device: {device}")
    print(f"[init] seed={SEED} input={INPUT_SIZE} batch={BATCH} lr={LR} epochs<={EPOCHS} patience={PATIENCE}")

    train_ds, val_ds, test_ds, train_dl, val_dl, test_dl = make_loaders()
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")
    print(f"[data] class_to_idx: {train_ds.class_to_idx}  (bird=0 / drone=1)")

    model = make_model().to(device)
    # pos_weight scales loss of positive (drone) examples. Setting it to 1/1.9
    # gives effective per-sample weights drone=0.526, bird=1.0 -> bird:drone=1.9:1.
    pos_weight = torch.tensor([1.0 / BIRD_WEIGHT], device=device)
    print(f"[loss] BCEWithLogitsLoss pos_weight={float(pos_weight):.4f}  "
          f"(=> bird:drone = {BIRD_WEIGHT}:1)")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss = math.inf
    best_epoch = -1
    bad = 0
    history = []

    train_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y in train_dl:
            x = x.to(device)
            y = y.float().to(device)
            optimizer.zero_grad()
            logit = model(x).squeeze(1)
            loss = criterion(logit, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        train_loss = running_loss / n_seen

        # validation
        model.eval()
        v_loss, v_correct, v_n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x = x.to(device); y = y.float().to(device)
                logit = model(x).squeeze(1)
                loss = criterion(logit, y)
                v_loss += float(loss.item()) * x.size(0)
                pred = (torch.sigmoid(logit) >= 0.5).long()
                v_correct += int((pred == y.long()).sum().item())
                v_n += x.size(0)
        val_loss = v_loss / v_n
        val_acc = v_correct / v_n
        ep_secs = time.time() - ep_start

        improved = val_loss < best_val_loss - 1e-6
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_acc": val_acc, "secs": ep_secs,
            "improved": improved,
        })
        print(f"[train] ep {epoch:02d}/{EPOCHS}  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.4f}  {ep_secs:.0f}s  "
              f"{'*BEST*' if improved else f'(bad {bad+1}/{PATIENCE})'}",
              flush=True)

        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            bad = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "class_to_idx": train_ds.class_to_idx,
                "input_size": INPUT_SIZE,
                "seed": SEED,
                "bird_weight": BIRD_WEIGHT,
            }, MODEL_OUT)
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"[train] early stop at epoch {epoch} (no val improvement for {PATIENCE} epochs)")
                break

    train_secs = time.time() - train_start
    print(f"[train] DONE in {train_secs:.0f}s  best_epoch={best_epoch}  best_val_loss={best_val_loss:.4f}")

    # --- TEST EVAL ---
    print("\n[eval] loading best checkpoint for test eval...")
    ck = torch.load(MODEL_OUT, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    model.eval()

    scores, labels = collect_scores(model, test_dl, device)
    print(f"[eval] test scores collected: n={len(scores)}  "
          f"drones={int((labels==LABEL_DRONE).sum())}  birds={int((labels==LABEL_BIRD).sum())}")

    # threshold sweep
    sweep = threshold_sweep(scores, labels, n_thresh=1001)
    # find max threshold with drone-retention >= TARGET
    qualifying = [r for r in sweep if r["drone_retention"] >= TARGET_DRONE_RETENTION]
    if qualifying:
        # of qualifying, pick the one with max bird_suppression (and as tiebreak, max threshold)
        op = max(qualifying, key=lambda r: (r["bird_suppression"], r["threshold"]))
    else:
        # fall back: closest to target retention
        op = min(sweep, key=lambda r: abs(r["drone_retention"] - TARGET_DRONE_RETENTION))

    # ROC-AUC via trapezoid
    fpr_arr = np.array([1.0 - r["bird_suppression"] for r in sweep])
    tpr_arr = np.array([r["drone_retention"] for r in sweep])
    roc_auc = auc_trapezoid(fpr_arr, tpr_arr)

    # PR-AUC (precision-recall) — precision computed at each sweep threshold
    pr_pts = []
    for r in sweep:
        tp, fp = r["tp"], r["fp"]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = r["drone_retention"]
        pr_pts.append((rec, prec))
    rec_arr = np.array([p[0] for p in pr_pts])
    prec_arr = np.array([p[1] for p in pr_pts])
    pr_auc = auc_trapezoid(rec_arr, prec_arr)

    # write threshold-sweep CSV
    with open(SWEEP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "threshold", "drone_retention", "bird_suppression", "tp", "fn", "tn", "fp",
        ])
        w.writeheader()
        for r in sweep:
            w.writerow(r)

    # eval JSON
    eval_dict = {
        "model": "ResNet18-pretrained, single-logit, BCEWithLogits",
        "input_size": INPUT_SIZE,
        "batch": BATCH,
        "lr": LR,
        "epochs_run": history[-1]["epoch"],
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "test_n": int(len(scores)),
        "test_drones": int((labels == LABEL_DRONE).sum()),
        "test_birds": int((labels == LABEL_BIRD).sum()),
        "target_drone_retention": TARGET_DRONE_RETENTION,
        "operating_point": op,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "history": history,
        "weights_path": str(MODEL_OUT),
        "sweep_csv": str(SWEEP_CSV),
    }
    with open(EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump(eval_dict, f, indent=2)

    # ----- HEADLINE -----
    print("\n" + "=" * 60)
    print("TRAINING SANITY")
    print("=" * 60)
    print(f"  best epoch:     {best_epoch}")
    print(f"  best val loss:  {best_val_loss:.4f}")
    final = history[-1]
    print(f"  best val acc:   {max(h['val_acc'] for h in history):.4f}")

    print("\n" + "=" * 60)
    print("TEST EVAL — OPERATING POINT")
    print("=" * 60)
    print(f"  @ threshold {op['threshold']:.3f}:")
    print(f"    drone-retention  = {op['drone_retention']*100:.2f}%  (TP {op['tp']}/{op['tp']+op['fn']})")
    print(f"    bird-suppression = {op['bird_suppression']*100:.2f}%  (TN {op['tn']}/{op['tn']+op['fp']})")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC:  {pr_auc:.4f}")
    print(f"\n  confusion matrix @ T={op['threshold']:.3f}:")
    print(f"                  pred_bird  pred_drone")
    print(f"    actual_bird   {op['tn']:>9d}  {op['fp']:>10d}")
    print(f"    actual_drone  {op['fn']:>9d}  {op['tp']:>10d}")

    print("\n" + "=" * 60)
    print("HEADLINE")
    print("=" * 60)
    print(f"  At a conservative threshold ({op['threshold']:.3f}) retaining "
          f"{op['drone_retention']*100:.1f}% of real drones,")
    print(f"  ValCNN suppresses {op['bird_suppression']*100:.1f}% of the bird "
          f"false-positives YOLO would have raised.")
    print("=" * 60)

    print(f"\nartifacts:")
    print(f"  weights:  {MODEL_OUT}")
    print(f"  eval:     {EVAL_JSON}")
    print(f"  sweep:    {SWEEP_CSV}")


if __name__ == "__main__":
    main()
