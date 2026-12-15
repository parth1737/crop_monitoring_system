# Soybean Drone Health & Disease Detection System

Real-time AI portal and edge-ready inference pipeline for detecting soybean crop diseases from **UAV aerial imagery/video** and **close-up leaf imagery**, paired with automated pesticide prescription recommendations.

---

## Architecture Overview

The system supports **three inference modes** routed automatically by resolution/aspect ratio (or selected manually in the web UI):

1. **UAV 4K Aerial Canopy Engine (`UAVAerialTileEngine`)** — Designed for wide-canopy drone footage (`1280×720` to `3840×2160`):
   * Slices aerial frames into canopy grids (`5×3` / `4×2` / `2×2`).
   * Filters bare-soil tiles using Excess Green (`ExG = 2G - R - B`).
   * Runs one batched TorchScript pass (`YOLOv8n-cls`, `224×224` tiles) across **4 UAV classes**: `Healthy`, `Rust`, `Semilooper_Pest_Attack`, `Soyabean_Mosaic`.
   * Aggregates frame-level diagnosis via tile probability pooling and tracks infected regions across video frames with `SimpleIoUTracker`.

2. **Option A 2-Stage Close-Up Engine (`TwoStageSoybeanEngine`)** — Designed for close-up leaf inspection:
   * **Stage 1 (`stage1_det_best.torchscript`)**: 2-class YOLOv8n detector (`Healthy` vs `Diseased`) localizes leaf regions.
   * **Stage 2 (`stage2_cls_best.torchscript`)**: Batched `YOLOv8n-cls` classifier trained on cropped ROIs + `ds3_agrisense` + `ds4` predicts **6 fine-grained classes**: `Caterpillar and Semilooper Pest Attack`, `Healthy`, `Rust`, `Spectoria_Brown_Spot`, `frog_eye`, `mosaic`.

3. **Baseline Single-Stage Detector (`outputs/best.pt`)** — Fallback 6-class YOLOv8n object detector.

All detected diseases map to treatment dosages, active ingredients, water volumes, spray intervals, and safety buffers via [`pesticide_knowledge_base.csv`](pesticide_knowledge_base.csv).

---

## Verified Benchmarks

### UAV 4K Aerial Canopy Model (`outputs/uav_classifier_metrics.json`)
Evaluated on **strictly held-out unseen DJI video clips** (zero frame/clip overlap with training):

| Evaluation Level | Top-1 Accuracy | Macro-F1 | Speed (CPU TorchScript) |
| :--- | :---: | :---: | :---: |
| **Tile-Level (`1,629` unseen tiles)** | **88.64%** | **86.35%** | — |
| **4K Full-Frame Aggregated (`181` frames)** | **91.71%** | **89.33%** | **16.16 ms** (`61.9 FPS` batched 8-tile) |

### Close-Up Leaf Models (`outputs/option_a_benchmark.json`)
Evaluated on `138` held-out test images (`210` ground-truth boxes):

| Model | Image Exact-Match Acc | Box Precision (`IoU>=0.5`) | Box Recall (`IoU>=0.5`) | Mean Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (`outputs/best.pt`)** | `55.07%` | `46.18%` | `60.48%` | `33.42 ms` (`29.92 FPS`) |
| **Option A (2-Stage TorchScript)** | **`63.04%`** | **`51.15%`** | `52.86%` | `36.31 ms` (`27.54 FPS`) |

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Web Portal (Single Command)
```bash
python app.py
```
Opens **`http://127.0.0.1:5000/`** featuring:
* **Drag-and-Drop Video Detector**: Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` drone flight videos with live progress bar, MJPEG bounding-box playback, deduplicated spray alerts, replay, and `.mp4` export.
* **Live Drone Stream**: Stream from the simulated 720p aerial UAV flight, USB camera/receiver (`0`), or custom `rtsp://` / `udp://` link.
* **5-Slot Batch Image Diagnosis**: Upload up to 5 images and generate 2-panel bounding box + prescription report cards.

### 3. CLI Inference & Training Workflows
```bash
# Headless real-time UAV stream / video inference
python drone_realtime_pipeline.py --mode uav --source path/to/drone_video.mp4

# Prepare datasets & train UAV 4K tiled classifier
python prepare_uav_dataset.py
python train_uav_classifier.py

# Prepare datasets & train Option A 2-stage pipeline
python prepare_option_a_datasets.py
python train_stage2_classifier.py
python train_stage1_detector.py
python benchmark_option_a.py
```

---

## Repository Structure

```text
crop_monitoring_system/
├── app.py                        # Flask portal (5-slot upload, drag-drop video, MJPEG live stream)
├── drone_realtime_pipeline.py    # TwoStageSoybeanEngine, UAVAerialTileEngine, SimpleIoUTracker
├── recommendation_engine.py      # Pesticide lookup from pesticide_knowledge_base.csv
├── pesticide_knowledge_base.csv  # Agronomic treatment prescriptions per disease class
├── report_utils.py               # Shared 2-panel OpenCV report renderer
├── cls_utils.py                  # Shared RAM-cached dataset loader & YOLOv8n-cls utilities
├── prepare_uav_dataset.py        # Clip-grouped, deduplicated 4K ExG-filtered UAV tile builder
├── train_uav_classifier.py       # 4-class UAV aerial classifier trainer + 4K & confounder eval
├── prepare_option_a_datasets.py  # 2-stage close-up detection & classification dataset builder
├── train_stage1_detector.py      # Stage 1 (Healthy vs Diseased) YOLOv8n detector trainer
├── train_stage2_classifier.py    # Stage 2 (6-class crop) YOLOv8n-cls classifier trainer
├── benchmark_option_a.py         # Baseline vs Option A benchmark & drone stream simulation
├── templates/index.html          # Glassmorphic web dashboard UI
├── static/css/style.css          # Dark-theme styling & drag-drop video zone styles
├── static/js/app.js              # Async 5-slot uploader, XHR video upload & telemetry poller
├── outputs/*.json                # Saved benchmark & evaluation metric reports
└── requirements.txt              # Python package dependencies
```
