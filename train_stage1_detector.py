"""
train_stage1_detector.py
========================
Trains the Stage 1 2-Class Leaf Anomaly Detector (0: Healthy, 1: Diseased)
by fine-tuning from outputs/best.pt with drone-oriented geometric & photometric augmentations.

Outputs:
  - outputs/stage1_det_best.pt
  - outputs/stage1_det_best.torchscript
  - outputs/option_a_stage1_metrics.json
"""

import os
import json
import time
import shutil
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

STAGE1_YAML = os.path.join(BASE_DIR, "dataset_stage1_detect", "data.yaml")
BASE_WEIGHTS = os.path.join(BASE_DIR, "outputs", "best.pt")
RUNS_PROJECT = os.path.join(BASE_DIR, "runs", "option_a")
OUT_WEIGHTS = os.path.join(BASE_DIR, "outputs", "stage1_det_best.pt")
OUT_TS = os.path.join(BASE_DIR, "outputs", "stage1_det_best.torchscript")
OUT_METRICS = os.path.join(BASE_DIR, "outputs", "option_a_stage1_metrics.json")


def train_stage1(epochs=12, imgsz=512, batch=16):
    if not os.path.exists(STAGE1_YAML):
        raise FileNotFoundError(f"Missing Stage 1 dataset YAML: {STAGE1_YAML}")

    device = "0" if torch.cuda.is_available() else "cpu"
    init_weights = BASE_WEIGHTS if os.path.exists(BASE_WEIGHTS) else "yolov8n.pt"
    print(f"Initializing Stage 1 (2-Class Detector) from {init_weights} on {device}...")

    model = YOLO(init_weights)
    t0 = time.time()
    model.train(
        data=STAGE1_YAML,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0 if device == "cpu" else 4,
        patience=8,
        amp=(device != "cpu"),
        cos_lr=True,
        lr0=0.005,
        lrf=0.05,
        close_mosaic=5,
        # Drone-specific geometric & lighting augmentations
        flipud=0.5,
        fliplr=0.5,
        scale=0.6,
        translate=0.1,
        perspective=0.0005,
        hsv_h=0.02,
        hsv_s=0.7,
        hsv_v=0.45,
        project=RUNS_PROJECT,
        name="stage1_detector",
        exist_ok=True,
        verbose=True,
    )
    elapsed_min = (time.time() - t0) / 60.0

    best_pt = os.path.join(RUNS_PROJECT, "stage1_detector", "weights", "best.pt")
    if not os.path.exists(best_pt):
        raise FileNotFoundError(f"Expected best weights not found at {best_pt}")

    shutil.copy2(best_pt, OUT_WEIGHTS)
    best_model = YOLO(OUT_WEIGHTS)

    val_res = best_model.val(data=STAGE1_YAML, split="val", imgsz=imgsz, verbose=False)
    test_res = best_model.val(data=STAGE1_YAML, split="test", imgsz=imgsz, verbose=False)

    # Export TorchScript for fast CPU / edge inference
    ts_path = best_model.export(format="torchscript", imgsz=imgsz, optimize=False)
    if ts_path and os.path.exists(ts_path) and os.path.abspath(ts_path) != os.path.abspath(OUT_TS):
        shutil.copy2(ts_path, OUT_TS)

    summary = {
        "architecture": "YOLOv8n (2-Class: Healthy vs Diseased)",
        "img_size": imgsz,
        "epochs": epochs,
        "training_minutes": round(elapsed_min, 2),
        "valid_metrics": {
            "precision": round(float(val_res.results_dict.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(val_res.results_dict.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(val_res.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(val_res.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        },
        "test_metrics": {
            "precision": round(float(test_res.results_dict.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(test_res.results_dict.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(test_res.results_dict.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(test_res.results_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
        },
    }
    with open(OUT_METRICS, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n=== STAGE 1 DETECTOR RESULTS ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    train_stage1()
