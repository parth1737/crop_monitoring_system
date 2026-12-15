# Soybean Drone Health & Disease Detection System

Real-time AI portal and edge-ready inference pipeline for detecting soybean crop diseases from **UAV aerial imagery/video** and **close-up leaf imagery**, paired with automated pesticide prescription recommendations.

---

## Models Used

| Engine / Role | Model Architecture | Size & Compute | Input Size | Output Classes | Formats | Verified Performance |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **UAV Aerial Canopy Classifier** (`UAVAerialTileEngine`) | **YOLOv8n-cls** (backbone transferred from `outputs/best.pt`, `150/158` tensors) | `2.72M` params · `3.4` GFLOPs | `224×224` (`ExG`-filtered canopy tiles) | **4**: `Healthy`, `Rust`, `Semilooper_Pest_Attack`, `Soyabean_Mosaic` | `.pt` / `.torchscript` | **91.71%** 4K frame Top-1 (`89.33%` Macro-F1) · **88.64%** tile Top-1 · `16.16 ms` (`61.9 FPS` batched 8-tile) |
| **Option A Stage 1: Leaf Anomaly Detector** (`TwoStageSoybeanEngine`) | **YOLOv8n** (anchor-free object detector, `355/355` tensors transferred) | `3.01M` params · `8.2` GFLOPs | `512×512` | **2**: `Healthy`, `Diseased` | `.pt` / `.torchscript` | **64.84%** test mAP@50 (`67.38%` P, `58.53%` R) · `20.9 ms` inference |
| **Option A Stage 2: Close-Up Disease Classifier** (`TwoStageSoybeanEngine`) | **YOLOv8n-cls** (backbone transferred from `outputs/best.pt`, `150/158` tensors) | `2.72M` params · `3.4` GFLOPs | `224×224` (batched ROI crops) | **6**: `Caterpillar_Pest_Attack`, `Healthy`, `Rust`, `Spectoria_Brown_Spot`, `frog_eye`, `mosaic` | `.pt` / `.torchscript` | **73.15%** test Top-1 (`72.57%` Macro-F1, `0.979` `Healthy` F1) across `499` test crops |
| **Baseline Single-Stage Detector** (fallback) | **YOLOv8n** | `3.01M` params · `8.1` GFLOPs | `640×640` | **6** leaf classes | `.pt` | **58.80%** valid mAP@50 (`73.04%` Mean IoU) · `55.07%` test exact-match (`33.42 ms` / `29.92 FPS`) |

All predictions map automatically to agronomic treatment guidelines (product, active ingredient, dosage/ha, water volume, spray interval, and safety buffer) via [`pesticide_knowledge_base.csv`](pesticide_knowledge_base.csv) and [`recommendation_engine.py`](recommendation_engine.py).

---

## How Exactly We Built It

### Step 1: Baseline Object Detection & Bottleneck Audit
* Started with a single-stage `YOLOv8n` model trained on `ds1_ws8FQ5jd9r` (`970` train / `278` valid / `138` test images, `640×640` stretched Roboflow export).
* **Audit finding**: The baseline plateaued at `58.80%` mAP@50 (`55.07%` test exact-match) because ground-truth boxes enclosed entire multi-symptom leaves with only one label, while `2,769` labeled images in `ds3_agrisense` and `158` in `ds4_G8h9jAjMPR` sat unused.

### Step 2: Option A — 2-Stage Detect-Then-Classify Upgrade (Close-Up Leaves)
* **Dataset Engineering** ([`prepare_option_a_datasets.py`](prepare_option_a_datasets.py)):
  * Collapsed `ds1` + `ds4` rust annotations into a 2-class Stage 1 localization set (`Healthy` vs `Diseased`, removing train/valid MD5 duplicates).
  * Combined `ds3_agrisense` (`2,769` images) + padded bounding-box crops from `ds1` + `ds4` rust into **`4,970` crops** (`3,505` train / `966` valid / `499` test) across 6 classes with zero train/val leakage.
* **Transfer Learning & Training** ([`train_stage1_detector.py`](train_stage1_detector.py), [`train_stage2_classifier.py`](train_stage2_classifier.py)):
  * Fine-tuned Stage 1 with drone geometric/photometric augmentations (`flipud`, `fliplr`, `scale=0.6`, `perspective`, `hsv`).
  * Trained Stage 2 using RAM-cached image loading (`InMemoryImageDataset` in [`cls_utils.py`](cls_utils.py)), differential learning rates (`0.35×` backbone / `1.0×` head), inverse-sqrt class weights, label smoothing (`0.05`), and `180°` rotations.
  * Exported both stages to **TorchScript**, lifting exact-match test accuracy from **`55.07%` → `63.04%`** and box precision from `46.18%` → `51.15%` at **`27.54 FPS` (`36.31 ms/frame`)** on CPU.

### Step 3: Real-Time Drone Streaming & Tracking Pipeline
* Built [`drone_realtime_pipeline.py`](drone_realtime_pipeline.py) for low-latency live video:
  * **`LatestFrameCapture`**: Bounded 1-slot threaded reader that drops stale buffered frames on live RTSP/UDP/webcam links so inference never lags behind the drone.
  * **Smart Stage 2 Fast-Path**: Confident `Healthy` Stage 1 boxes (`conf >= 0.70`) skip Stage 2; remaining ROIs are stacked into a single batched forward pass.
  * **`SimpleIoUTracker` + `TrackSmoother`**: Zero-dependency NumPy IoU tracker (`iou_thresh=0.25`, `max_lost=8`) paired with `3-of-7` frame majority confirmation so transient noise never triggers false alerts and each infected plant triggers **one deduplicated spray alert** per flight pass.

### Step 4: UAV 4K Aerial Canopy Pipeline (`UAV_Crop_datasets`)
* **Exploratory Data Analysis (EDA)** on `2,842` real DJI 4K (`3840×2160`) drone images uncovered 5 critical ML risks:
  1. Images were sequential frames extracted from only `~27` video clips (random splitting would leak near-identical frames).
  2. `3` within-class duplicates + `4` cross-class exact duplicates existed across disease folders.
  3. `Healthy_Soyabean` (`280` frames, `1` sequence) showed sparse early-stage rows with `~40%` dark soil, creating a soil-vs-canopy shortcut.
  4. Resizing 4K → `224×224` (`17×` downscale) obliterated small chewing holes and rust pustules.
  5. Flight brightness differed across days (`mean_luma = 76.3` in `rust` vs `115.0` in `Semilooper`).
* **Pipeline Solution** ([`prepare_uav_dataset.py`](prepare_uav_dataset.py), [`train_uav_classifier.py`](train_uav_classifier.py)):
  * Removed exact duplicates and split strictly by **DJI video clip ID** (with chronological buffer gaps for `Healthy_Soyabean`).
  * Sliced 4K frames into a `5×3` grid (`768×720` tiles → `256×256`), preserving **`~5.7×` finer lesion resolution**, and filtered out bare-soil tiles using **Excess Green (`ExG = 2G - R - B > 18`, `>= 50%` vegetation pixels)**.
  * Trained `YOLOv8n-cls` (`150/158` transferred weights, `360°` flips/rotations, strong `ColorJitter` against lighting shortcuts, class weights, label smoothing `0.08`), reaching **`88.64%` tile accuracy** and **`91.71%` 4K full-frame aggregated accuracy** on unseen video clips at **`16.16 ms` (`61.9 FPS` batched 8-tile)**.

### Step 5: Unified Web Portal & Drag-and-Drop Video UX
* Built [`app.py`](app.py), [`templates/index.html`](templates/index.html), [`static/css/style.css`](static/css/style.css), and [`static/js/app.js`](static/js/app.js) with single-command startup (`python app.py`):
  * **`Auto` Engine Router**: Automatically routes wide/HD/4K drone frames (`width >= 1100` or `aspect >= 1.55`) to `UAVAerialTileEngine` and close-up leaf photos to `TwoStageSoybeanEngine`.
  * **Drag-and-Drop Video Detector**: Supports `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v` with live upload progress, frame-by-frame MJPEG detection preview, deduplicated pesticide summaries, replay, and `.mp4` download.
  * **Simulated 720p UAV Drone Flight**: Plays sequential unseen 16:9 aerial frames from `UAV_Crop_datasets` with non-overlapping HUD and tile labels.
  * **5-Slot Batch Image Diagnosis**: Generates 2-panel cards (Bounding Boxes + Soybean Disease & Pesticide Report via [`report_utils.py`](report_utils.py)).

---

## Most Important Things to Know About This Project

1. **Weights & Raw Datasets Are Intentionally Excluded from Git**:
   * `.gitignore` excludes `*.pt`, `*.torchscript`, `*.mp4`, `UAV_Crop_datasets/`, `dataset/`, and generated tile folders to keep the repository lightweight.
   * Run the dataset prep and training scripts listed under Quickstart to generate `outputs/*.pt` and `outputs/*.torchscript` locally (or place pre-trained weights in `outputs/`).
2. **Always Use `Auto` (or Match the Model to Camera Altitude)**:
   * **Aerial drone views** (`1280×720` to `4K`) should run on **`UAVAerialTileEngine`**.
   * **Close-up single-leaf photos** should run on **`TwoStageSoybeanEngine` (Option A)**.
3. **Known Confounder & Generalization Caveat (`Healthy_Soyabean`)**:
   * In `UAV_Crop_datasets`, all `280` `Healthy_Soyabean` frames come from a younger-stage crop sequence with visible soil gaps between rows. While `ExG` filtering stripped out bare-soil tiles, testing the UAV model on close-up single healthy leaves (`ds3_agrisense`) scored `33.33%` (`5/15`). Collecting **mature closed-canopy healthy UAV flights** is the #1 data improvement for future field versions.
4. **Stage 1 Recall Ceiling on CPU vs GPU**:
   * Stage 1 was trained for `12` epochs at `512×512` on CPU (`Stage 1 Recall = 58.53%`, end-to-end Option A Recall = `52.86%`). Any leaf missed by Stage 1 is never passed to Stage 2. Training Stage 1 on a CUDA GPU for `50–80` epochs at `640×640` is the fastest way to lift Option A recall.
5. **Browser Playback vs `.mp4` Export**:
   * Live video detection streams as **MJPEG** (`/api/drone/video_feed`) for universal browser compatibility without codec plugins, while saving downloadable output videos via OpenCV (`mp4v`) in `static/outputs/`.
6. **Edge Deployment Path**:
   * All hot-path inference models are already exported to **TorchScript**. On NVIDIA Jetson hardware, export `stage1_det_best.pt`, `stage2_cls_best.pt`, and `uav_cls_best.pt` to **TensorRT (FP16/INT8)**; on Intel/AMD ground-station laptops, export to **OpenVINO**.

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
Open **`http://127.0.0.1:5000/`** to drag & drop drone videos, stream from webcam/RTSP/simulated 720p UAV flight, or analyze up to 5 images at once.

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
