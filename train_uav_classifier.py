"""
train_uav_classifier.py
=======================
ML Pipeline Phase 3 & 4 for UAV_Crop_datasets:
  - Trains a 4-Class UAV Aerial Tile Classifier (YOLOv8n-cls transferred from outputs/best.pt)
    with In-Memory caching, class-balanced loss, label smoothing, and strong brightness/rotation
    augmentations to defeat lighting & soil confounders.
  - Evaluates strictly on unseen video clips at BOTH:
      1. Tile Level (256x256 canopy tiles)
      2. 4K Full-Frame Level (aggregated across each 3840x2160 image's tiles)
  - Runs a Closed-Canopy Healthy Confounder Sanity Check on ds3_agrisense Healthy leaves.
  - Exports PyTorch checkpoint + TorchScript (.torchscript) for real-time UAV inference.
"""

import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

UAV_TILES_DIR = os.path.join(BASE_DIR, "dataset_uav_tiles")
MANIFEST_PATH = os.path.join(UAV_TILES_DIR, "split_manifest.json")
DET_WEIGHTS = os.path.join(BASE_DIR, "outputs", "best.pt")
OUT_WEIGHTS = os.path.join(BASE_DIR, "outputs", "uav_cls_best.pt")
OUT_TS = os.path.join(BASE_DIR, "outputs", "uav_cls_best.torchscript")
OUT_METRICS = os.path.join(BASE_DIR, "outputs", "uav_classifier_metrics.json")

IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 20
LR = 1.5e-3
SEED = 42


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class InMemoryTileDataset(Dataset):
    """Caches 256x256 RGB tiles in RAM to eliminate Windows worker-spawn overhead."""

    def __init__(self, root, transform=None):
        base = datasets.ImageFolder(root)
        self.classes = base.classes
        self.class_to_idx = base.class_to_idx
        self.targets = base.targets
        self.samples = base.samples
        self.transform = transform
        self.images = []
        for path, _ in base.samples:
            with Image.open(path) as im:
                self.images.append(im.convert("RGB").copy())

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def build_uav_classifier(num_classes):
    cls_wrapper = YOLO("yolov8n-cls.yaml")
    cls_model = cls_wrapper.model
    head = cls_model.model[-1]
    head.linear = nn.Linear(head.linear.in_features, num_classes)
    cls_model.nc = num_classes

    if os.path.exists(DET_WEIGHTS):
        det_wrapper = YOLO(DET_WEIGHTS)
        det_sd = det_wrapper.model.state_dict()
        cls_sd = cls_model.state_dict()
        transferred = 0
        for k, v in cls_sd.items():
            if k in det_sd and det_sd[k].shape == v.shape:
                cls_sd[k] = det_sd[k].clone()
                transferred += 1
        cls_model.load_state_dict(cls_sd)
        print(f"Transferred {transferred}/{len(cls_sd)} backbone tensors from {DET_WEIGHTS}", flush=True)
    return cls_model


def compute_metrics(preds, targets, class_names):
    preds = np.array(preds)
    targets = np.array(targets)
    acc = float(np.mean(preds == targets))
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1

    per_class = {}
    f1s = []
    for idx, cname in enumerate(class_names):
        tp = int(cm[idx, idx])
        fp = int(np.sum(cm[:, idx]) - tp)
        fn = int(np.sum(cm[idx, :]) - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(np.sum(targets == idx)),
        }
    return {
        "top1_accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_tiles(model, loader, device, class_names):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            probs = out[0] if isinstance(out, (tuple, list)) else torch.softmax(out, dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(y.numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())
    metrics = compute_metrics(all_preds, all_targets, class_names)
    return metrics, all_probs


def evaluate_full_frames(model, split_name, eval_tf, device, class_names):
    """Aggregates tile probabilities per 4K source frame from split_manifest.json."""
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)
    entries = manifest.get(split_name, [])
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    model.eval()
    frame_preds, frame_targets = [], []
    with torch.no_grad():
        for entry in entries:
            tiles_rel = entry["tiles"]
            if not tiles_rel:
                continue
            batch = []
            for trel in tiles_rel:
                tp = os.path.join(UAV_TILES_DIR, trel)
                if not os.path.exists(tp):
                    continue
                with Image.open(tp) as im:
                    batch.append(eval_tf(im.convert("RGB")))
            if not batch:
                continue
            x = torch.stack(batch, dim=0).to(device)
            out = model(x)
            probs = out[0] if isinstance(out, (tuple, list)) else torch.softmax(out, dim=1)
            mean_prob = probs.mean(dim=0)
            frame_preds.append(int(torch.argmax(mean_prob).item()))
            frame_targets.append(cls_to_idx[entry["class_name"]])

    return compute_metrics(frame_preds, frame_targets, class_names)


def evaluate_closed_canopy_confounder(model, eval_tf, device, class_names):
    """Checks whether Healthy_Soyabean generalizes to closed-canopy Healthy leaves (ds3_agrisense)."""
    ds3_healthy = os.path.join(BASE_DIR, "dataset", "ds3_agrisense", "test", "Soyabean_Healthy")
    if not os.path.isdir(ds3_healthy) or "Healthy" not in class_names:
        return None
    healthy_idx = class_names.index("Healthy")
    imgs = []
    for fn in sorted(os.listdir(ds3_healthy)):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            with Image.open(os.path.join(ds3_healthy, fn)) as im:
                imgs.append(eval_tf(im.convert("RGB")))
    if not imgs:
        return None
    model.eval()
    with torch.no_grad():
        x = torch.stack(imgs, dim=0).to(device)
        out = model(x)
        probs = out[0] if isinstance(out, (tuple, list)) else torch.softmax(out, dim=1)
        preds = torch.argmax(probs, dim=1).cpu().numpy()
    acc = float(np.mean(preds == healthy_idx))
    dist = {class_names[i]: int(np.sum(preds == i)) for i in range(len(class_names))}
    return {"ds3_closed_canopy_healthy_acc": round(acc, 4), "n_samples": len(imgs), "pred_distribution": dist}


def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training UAV 4-Class Classifier on {device} (threads={torch.get_num_threads()})", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.70, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.03),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = InMemoryTileDataset(os.path.join(UAV_TILES_DIR, "train"), transform=train_tf)
    val_ds = InMemoryTileDataset(os.path.join(UAV_TILES_DIR, "valid"), transform=eval_tf)
    test_ds = InMemoryTileDataset(os.path.join(UAV_TILES_DIR, "test"), transform=eval_tf)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}", flush=True)
    print(f"Tile Splits: train={len(train_ds)}, valid={len(val_ds)}, test={len(test_ds)}", flush=True)

    counts = np.bincount(train_ds.targets, minlength=num_classes).astype(np.float32)
    weights = np.sqrt(counts.max() / np.maximum(counts, 1.0))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    print("Class loss weights:", {c: round(float(w), 3) for c, w in zip(class_names, weights)}, flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_uav_classifier(num_classes).to(device)
    for p in model.parameters():
        p.requires_grad = True

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("model.9.")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("model.9.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": LR * 0.35}, {"params": head_params, "lr": LR}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.08)

    best_score = -1.0
    best_val_tile_metrics = None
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
        val_tile_metrics, _ = evaluate_tiles(model, val_loader, device, class_names)
        score = 0.5 * val_tile_metrics["top1_accuracy"] + 0.5 * val_tile_metrics["macro_f1"]

        marker = ""
        if score > best_score:
            best_score = score
            best_val_tile_metrics = val_tile_metrics
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": IMG_SIZE,
                    "epoch": epoch,
                    "val_metrics": val_tile_metrics,
                },
                OUT_WEIGHTS,
            )
            marker = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({time.time()-ep_t0:.1f}s) | "
            f"loss={train_loss:.4f} | val_tile_acc={val_tile_metrics['top1_accuracy']:.4f} | "
            f"val_macro_f1={val_tile_metrics['macro_f1']:.4f}{marker}",
            flush=True,
        )

    total_min = (time.time() - t_start) / 60.0
    print(f"\nTraining finished in {total_min:.2f} minutes.", flush=True)

    ckpt = torch.load(OUT_WEIGHTS, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_tile_metrics, _ = evaluate_tiles(model, test_loader, device, class_names)
    val_frame_metrics = evaluate_full_frames(model, "valid", eval_tf, device, class_names)
    test_frame_metrics = evaluate_full_frames(model, "test", eval_tf, device, class_names)
    confounder_check = evaluate_closed_canopy_confounder(model, eval_tf, device, class_names)

    # Export TorchScript + benchmark batched 8-tile 4K latency
    example = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    traced = torch.jit.trace(model, example)
    traced.save(OUT_TS)

    bench_in = torch.zeros(8, 3, IMG_SIZE, IMG_SIZE, device=device)
    with torch.no_grad():
        traced(bench_in)
        t0 = time.perf_counter()
        for _ in range(15):
            traced(bench_in)
        ms_per_4k_frame = ((time.perf_counter() - t0) / 15.0) * 1000.0

    summary = {
        "architecture": "YOLOv8n-cls (4-Class UAV 4K ExG-Tiled Classifier)",
        "img_size": IMG_SIZE,
        "epochs": EPOCHS,
        "training_minutes": round(total_min, 2),
        "class_names": class_names,
        "valid_tile_metrics": best_val_tile_metrics,
        "test_tile_metrics": test_tile_metrics,
        "valid_4k_frame_metrics": val_frame_metrics,
        "test_4k_frame_metrics": test_frame_metrics,
        "confounder_sanity_check": confounder_check,
        "batched_8tile_latency_ms": round(ms_per_4k_frame, 2),
        "batched_8tile_fps": round(1000.0 / max(ms_per_4k_frame, 1e-6), 2),
    }
    with open(OUT_METRICS, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n=== UAV TEST RESULTS (UNSEEN VIDEO CLIPS) ===")
    print(f"Tile-Level (n={len(test_ds)}): Top-1={test_tile_metrics['top1_accuracy']*100:.2f}% | Macro-F1={test_tile_metrics['macro_f1']*100:.2f}%")
    print(f"4K Full-Frame Aggregated: Top-1={test_frame_metrics['top1_accuracy']*100:.2f}% | Macro-F1={test_frame_metrics['macro_f1']*100:.2f}%")
    print("Per-Class 4K Full-Frame:", test_frame_metrics["per_class"])
    print("Confounder Sanity Check:", confounder_check)
    print(f"8-Tile 4K Batched Inference Latency: {ms_per_4k_frame:.2f} ms ({1000.0/ms_per_4k_frame:.1f} FPS)")


if __name__ == "__main__":
    train()
