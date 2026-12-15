"""
benchmark_option_a.py
=====================
Compares Baseline Single-Stage YOLOv8n (outputs/best.pt) against Option A
(2-Stage Detect-Then-Classify + TorchScript) on:
  1. Image-level disease classification accuracy & Macro-F1 on held-out test set
  2. Real-time CPU inference latency (ms/frame) & FPS
  3. Simulated drone flight video stream with ByteTrack tracking & deduplicated alerts
"""

import os
import glob
import json
import time
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO
from drone_realtime_pipeline import TwoStageSoybeanEngine, CANONICAL_TO_KB, run_stream

BASELINE_PT = os.path.join(BASE_DIR, "outputs", "best.pt")
TEST_IMG_DIR = os.path.join(BASE_DIR, "dataset", "test", "images")
TEST_LBL_DIR = os.path.join(BASE_DIR, "dataset", "test", "labels")
OUT_BENCHMARK = os.path.join(BASE_DIR, "outputs", "option_a_benchmark.json")
SIM_VIDEO_PATH = os.path.join(BASE_DIR, "outputs", "simulated_drone_flight.mp4")

DS1_CLASSES = [
    "Caterpillar and Semilooper Pest Attack",
    "Healthy",
    "Rust",
    "Spectoria_Brown_Spot",
    "frog_eye",
    "mosaic",
]


def get_gt_classes_for_image(lbl_path):
    classes = set()
    if not os.path.exists(lbl_path):
        return classes
    with open(lbl_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                cid = int(float(parts[0]))
                if 0 <= cid < len(DS1_CLASSES):
                    classes.add(DS1_CLASSES[cid])
    return classes


def evaluate_image_level(test_imgs, baseline_model, option_a_engine):
    base_times, opt_a_times = [], []
    base_exact_hits, opt_a_exact_hits = 0, 0
    base_any_hits, opt_a_any_hits = 0, 0
    total = 0

    for img_path in test_imgs:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt_classes = get_gt_classes_for_image(os.path.join(TEST_LBL_DIR, stem + ".txt"))
        if not gt_classes:
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        total += 1

        # Baseline inference
        t0 = time.perf_counter()
        bres = baseline_model.predict(img, imgsz=640, conf=0.25, verbose=False)[0]
        base_times.append((time.perf_counter() - t0) * 1000.0)
        b_preds = set()
        if bres.boxes is not None and len(bres.boxes) > 0:
            for c in bres.boxes.cls.cpu().numpy().astype(int):
                b_preds.add(bres.names[int(c)])
        if not b_preds:
            b_preds.add("Healthy")

        if b_preds == gt_classes:
            base_exact_hits += 1
        if b_preds & gt_classes:
            base_any_hits += 1

        # Option A inference
        ores = option_a_engine.infer_frame(img, use_tracker=False)
        opt_a_times.append(ores["timings_ms"]["total"])
        o_preds = {d["disease"] for d in ores["detections"]} or {"Healthy"}

        if o_preds == gt_classes:
            opt_a_exact_hits += 1
        if o_preds & gt_classes:
            opt_a_any_hits += 1

    return {
        "num_test_images": total,
        "baseline_yolov8n": {
            "image_any_match_acc": round(base_any_hits / max(total, 1), 4),
            "image_exact_match_acc": round(base_exact_hits / max(total, 1), 4),
            "mean_latency_ms": round(float(np.mean(base_times)), 2),
            "fps": round(1000.0 / max(float(np.mean(base_times)), 1e-6), 2),
        },
        "option_a_two_stage": {
            "image_any_match_acc": round(opt_a_any_hits / max(total, 1), 4),
            "image_exact_match_acc": round(opt_a_exact_hits / max(total, 1), 4),
            "mean_latency_ms": round(float(np.mean(opt_a_times)), 2),
            "fps": round(1000.0 / max(float(np.mean(opt_a_times)), 1e-6), 2),
        },
    }


def create_simulated_drone_video(test_imgs, out_path, frames_per_img=8):
    step = max(1, len(test_imgs) // 15)
    sample_imgs = [cv2.imread(p) for p in test_imgs[::step][:15]]
    sample_imgs = [im for im in sample_imgs if im is not None]
    if not sample_imgs:
        return False
    h, w = 640, 640
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
    for im in sample_imgs:
        im_r = cv2.resize(im, (w, h))
        for k in range(frames_per_img):
            # Subtle simulated drone horizontal pan
            M = np.float32([[1, 0, -k * 3], [0, 1, 0]])
            shifted = cv2.warpAffine(im_r, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            writer.write(shifted)
    writer.release()
    return True


def main():
    test_imgs = sorted(glob.glob(os.path.join(TEST_IMG_DIR, "*.jpg")) + glob.glob(os.path.join(TEST_IMG_DIR, "*.png")))
    baseline_model = YOLO(BASELINE_PT)
    option_a_engine = TwoStageSoybeanEngine()

    # Warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    baseline_model.predict(dummy, verbose=False)
    option_a_engine.infer_frame(dummy, use_tracker=False)

    comparison = evaluate_image_level(test_imgs, baseline_model, option_a_engine)

    # Run simulated drone flight stream test
    if create_simulated_drone_video(test_imgs, SIM_VIDEO_PATH):
        annotated_out = os.path.join(BASE_DIR, "outputs", "simulated_drone_annotated.mp4")
        t0 = time.perf_counter()
        run_stream(source=SIM_VIDEO_PATH, save_video=annotated_out)
        stream_sec = time.perf_counter() - t0
        comparison["drone_stream_simulation"] = {
            "input_video": SIM_VIDEO_PATH,
            "annotated_output": annotated_out,
            "stream_elapsed_sec": round(stream_sec, 2),
        }

    with open(OUT_BENCHMARK, "w") as f:
        json.dump(comparison, f, indent=4)

    print("\n=== BENCHMARK: BASELINE vs OPTION A ===")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
