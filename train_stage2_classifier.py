"""
train_stage2_classifier.py
==========================
Trains the Stage 2 6-class Soybean Disease Classifier (YOLOv8n-cls architecture)
initialized from the soybean-adapted backbone weights in outputs/best.pt.

Features for drone & field robustness:
  - 150/158 tensor transfer from outputs/best.pt (no external download required)
  - Differential learning rates (0.25x backbone, 1.0x head) + CosineAnnealingLR
  - Drone viewpoint augmentations (360-deg rotation, H/V flips, scale crop, color jitter)
  - Class-balanced CrossEntropyLoss with label smoothing (handles minority frog_eye class)
  - Evaluates Top-1 Accuracy, Macro-F1, and Per-Class metrics on valid & test splits
  - Exports both PyTorch checkpoint and TorchScript (.torchscript) for low-latency CPU/edge inference
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from cls_utils import InMemoryImageDataset, build_yolo_classifier, evaluate_cls_loader, set_seed

STAGE2_DIR = os.path.join(BASE_DIR, "dataset_stage2_classify")
DET_WEIGHTS = os.path.join(BASE_DIR, "outputs", "best.pt")
OUT_WEIGHTS = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.pt")
OUT_TS = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.torchscript")
OUT_METRICS = os.path.join(BASE_DIR, "outputs", "option_a_stage2_metrics.json")

IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 25
LR = 1.5e-3
SEED = 42


def build_classifier_model(num_classes):
    return build_yolo_classifier(num_classes, DET_WEIGHTS)


def evaluate_loader(model, loader, device, class_names):
    return evaluate_cls_loader(model, loader, device, class_names, include_cm=False)


def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Stage 2 Classifier on {device} (CPU threads={torch.get_num_threads()})", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        transforms.ToTensor(),  # scales [0, 255] -> [0.0, 1.0] matching Ultralytics cls preprocessing
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = InMemoryImageDataset(os.path.join(STAGE2_DIR, "train"), transform=train_tf)
    val_ds = InMemoryImageDataset(os.path.join(STAGE2_DIR, "valid"), transform=eval_tf)
    test_ds = InMemoryImageDataset(os.path.join(STAGE2_DIR, "test"), transform=eval_tf)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}", flush=True)
    print(f"Splits: train={len(train_ds)}, valid={len(val_ds)}, test={len(test_ds)}", flush=True)

    # Mild inverse-sqrt class weights to boost minority classes (e.g., frog_eye) without instability
    counts = np.bincount(train_ds.targets, minlength=num_classes).astype(np.float32)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    print("Class loss weights:", {c: round(float(w), 3) for c, w in zip(class_names, weights)}, flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_classifier_model(num_classes).to(device)
    for p in model.parameters():
        p.requires_grad = True

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("model.9.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("model.9.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": LR * 0.35}, {"params": head_params, "lr": LR}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    best_score = -1.0
    best_val_metrics = None
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_metrics = evaluate_loader(model, val_loader, device, class_names)
        score = 0.5 * val_metrics["top1_accuracy"] + 0.5 * val_metrics["macro_f1"]

        marker = ""
        if score > best_score:
            best_score = score
            best_val_metrics = val_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": IMG_SIZE,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                OUT_WEIGHTS,
            )
            marker = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({time.time()-ep_t0:.1f}s) | "
            f"loss={train_loss:.4f} | val_acc={val_metrics['top1_accuracy']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}{marker}",
            flush=True,
        )

    total_min = (time.time() - t_start) / 60.0
    print(f"\nTraining finished in {total_min:.2f} minutes.")

    # Load best checkpoint for final test evaluation and TorchScript export
    ckpt = torch.load(OUT_WEIGHTS, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test_metrics = evaluate_loader(model, test_loader, device, class_names)

    # Export TorchScript for fast runtime inference
    example = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    traced = torch.jit.trace(model, example)
    traced.save(OUT_TS)
    print(f"Saved PyTorch weights -> {OUT_WEIGHTS}")
    print(f"Saved TorchScript    -> {OUT_TS}")

    summary = {
        "architecture": "YOLOv8n-cls (soybean-backbone transfer)",
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "training_minutes": round(total_min, 2),
        "class_names": class_names,
        "valid_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }
    with open(OUT_METRICS, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n=== STAGE 2 TEST SET RESULTS ===")
    print(f"Top-1 Accuracy: {test_metrics['top1_accuracy']*100:.2f}% | Macro-F1: {test_metrics['macro_f1']*100:.2f}%")
    for cname, m in test_metrics["per_class"].items():
        print(f"  - {cname:24s}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (n={m['support']})")


if __name__ == "__main__":
    train()
