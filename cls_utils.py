"""
cls_utils.py
============
Shared dataset caching, YOLOv8n-cls backbone weight transfer, and classification
evaluation utilities used by train_stage2_classifier.py and train_uav_classifier.py.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import datasets
from PIL import Image

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class InMemoryImageDataset(Dataset):
    """Preloads resized RGB images into RAM to avoid Windows DataLoader spawn overhead."""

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


def build_yolo_classifier(num_classes, det_weights_path=None):
    """Builds YOLOv8n-cls and transfers matching soybean backbone weights from detection checkpoint."""
    cls_wrapper = YOLO("yolov8n-cls.yaml")
    cls_model = cls_wrapper.model
    head = cls_model.model[-1]
    head.linear = nn.Linear(head.linear.in_features, num_classes)
    cls_model.nc = num_classes

    if det_weights_path and os.path.exists(det_weights_path):
        det_wrapper = YOLO(det_weights_path)
        det_sd = det_wrapper.model.state_dict()
        cls_sd = cls_model.state_dict()
        transferred = 0
        for k, v in cls_sd.items():
            if k in det_sd and det_sd[k].shape == v.shape:
                cls_sd[k] = det_sd[k].clone()
                transferred += 1
        cls_model.load_state_dict(cls_sd)
        print(f"Transferred {transferred}/{len(cls_sd)} backbone tensors from {det_weights_path}", flush=True)
    return cls_model


def compute_classification_metrics(preds, targets, class_names, include_cm=False):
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

    metrics = {
        "top1_accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }
    if include_cm:
        metrics["confusion_matrix"] = cm.tolist()
    return metrics


def evaluate_cls_loader(model, loader, device, class_names, include_cm=False):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            probs = out[0] if isinstance(out, (tuple, list)) else torch.softmax(out, dim=1)
            preds = torch.argmax(probs, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(y.numpy().tolist())
    return compute_classification_metrics(all_preds, all_targets, class_names, include_cm=include_cm)
