"""
train_efficientnetv2s.py
========================
Trains EfficientNetV2-S on the drone classification dataset
(fixed_wing / rotary_wing / unknown) and saves the best weights
to models/efficientnetv2s_drone_best.pth.

The classifier head matches exactly what Audit_pipeline.py expects.

USAGE
-----
    python scripts/train_efficientnetv2s.py
"""

import os, sys, time, copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

# ── Paths ──────────────────────────────────────────────────────
ROOT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TRAIN_DIR = os.path.join(ROOT, 'cnn', 'train')
VAL_DIR   = os.path.join(ROOT, 'cnn', 'val')
MODEL_OUT = os.path.join(ROOT, 'models', 'efficientnetv2s_drone_best.pth')

# ── Hyper-params ───────────────────────────────────────────────
EPOCHS_HEAD  = 5      # freeze backbone, train head only
EPOCHS_FULL  = 20     # unfreeze all, fine-tune
BATCH_SIZE   = 32
LR_HEAD      = 1e-3
LR_FULL      = 3e-4
CLASS_NAMES  = ['fixed_wing', 'rotary_wing', 'unknown']

# ── Transforms ─────────────────────────────────────────────────
# 224x224 matches what Audit_pipeline.py uses at inference
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.2, hue=0.05),
    transforms.RandomRotation(20),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def make_loader(path, tf, shuffle):
    ds = datasets.ImageFolder(path, transform=tf)
    return DataLoader(ds, batch_size=BATCH_SIZE,
                      shuffle=shuffle, num_workers=0,
                      pin_memory=True)


def build_model(device):
    m = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_f, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, len(CLASS_NAMES))
    )
    return m.to(device)


def freeze_backbone(model):
    for name, p in model.named_parameters():
        if 'classifier' not in name:
            p.requires_grad = False


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
            total      += imgs.size(0)
    return total_loss / total, correct / total


def train(device):
    print(f'Device : {device}')
    train_loader = make_loader(TRAIN_DIR, train_tf, shuffle=True)
    val_loader   = make_loader(VAL_DIR,   val_tf,   shuffle=False)

    # Verify class order matches CLASS_NAMES
    detected = train_loader.dataset.classes
    if detected != CLASS_NAMES:
        print(f'WARNING: dataset class order {detected} != expected {CLASS_NAMES}')
        print('Continuing, but check class labels in your pipeline.')

    n_train = len(train_loader.dataset)
    n_val   = len(val_loader.dataset)
    print(f'Train  : {n_train} images  |  Val: {n_val} images')
    print(f'Classes: {detected}')

    model     = build_model(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc  = 0.0
    best_wts  = copy.deepcopy(model.state_dict())

    # ── Phase 1: head only ────────────────────────────────────
    print(f'\n--- Phase 1: head warm-up ({EPOCHS_HEAD} epochs) ---')
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_HEAD)

    for epoch in range(1, EPOCHS_HEAD + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion,
                                    optimizer, device, train=False)
        scheduler.step()
        elapsed = time.time() - t0
        print(f'  Ep {epoch:02d}/{EPOCHS_HEAD}  '
              f'train {tr_acc:.3f} ({tr_loss:.4f})  '
              f'val {vl_acc:.3f} ({vl_loss:.4f})  '
              f'{elapsed:.0f}s')
        if vl_acc > best_acc:
            best_acc = vl_acc
            best_wts = copy.deepcopy(model.state_dict())
            print(f'    ** new best val acc: {best_acc:.4f}')

    # ── Phase 2: full fine-tune ───────────────────────────────
    print(f'\n--- Phase 2: full fine-tune ({EPOCHS_FULL} epochs) ---')
    unfreeze_all(model)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=LR_FULL, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_FULL, eta_min=1e-6)

    for epoch in range(1, EPOCHS_FULL + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion,
                                    optimizer, device, train=False)
        scheduler.step()
        elapsed = time.time() - t0
        print(f'  Ep {epoch:02d}/{EPOCHS_FULL}  '
              f'train {tr_acc:.3f} ({tr_loss:.4f})  '
              f'val {vl_acc:.3f} ({vl_loss:.4f})  '
              f'{elapsed:.0f}s')
        if vl_acc > best_acc:
            best_acc = vl_acc
            best_wts = copy.deepcopy(model.state_dict())
            print(f'    ** new best val acc: {best_acc:.4f}')

    # ── Save ──────────────────────────────────────────────────
    model.load_state_dict(best_wts)
    torch.save(best_wts, MODEL_OUT)
    print(f'\nBest val accuracy : {best_acc:.4f}')
    print(f'Saved             : {MODEL_OUT}')


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(device)
