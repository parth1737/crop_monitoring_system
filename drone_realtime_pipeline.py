"""
drone_realtime_pipeline.py
==========================
Option A Real-Time Drone Pipeline:
  Stage 1: 2-Class Leaf/Anomaly Detector (Healthy vs Diseased) via YOLOv8n / TorchScript
  Stage 2: Batched 6-Class Disease Classifier (YOLOv8n-cls / TorchScript) on Diseased/Ambiguous ROIs
  Tracking: ByteTrack multi-frame ID persistence + N-of-M temporal smoothing & deduplication
  Streaming: Lock-free producer-consumer capture thread for RTSP/UDP/Webcam/Video files
"""

import os
import json
import time
import threading
from collections import defaultdict, deque
import cv2
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO
from recommendation_engine import PesticideRecommendationEngine

DEFAULT_STAGE1_TS = os.path.join(BASE_DIR, "outputs", "stage1_det_best.torchscript")
DEFAULT_STAGE1_PT = os.path.join(BASE_DIR, "outputs", "stage1_det_best.pt")
DEFAULT_STAGE2_TS = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.torchscript")
DEFAULT_STAGE2_PT = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.pt")
DEFAULT_STAGE2_META = os.path.join(BASE_DIR, "outputs", "option_a_stage2_metrics.json")
DEFAULT_UAV_TS = os.path.join(BASE_DIR, "outputs", "uav_cls_best.torchscript")
DEFAULT_UAV_PT = os.path.join(BASE_DIR, "outputs", "uav_cls_best.pt")
DEFAULT_UAV_META = os.path.join(BASE_DIR, "outputs", "uav_classifier_metrics.json")

CANONICAL_TO_KB = {
    "Caterpillar_Pest_Attack": "Caterpillar and Semilooper Pest Attack",
    "Healthy": "Healthy",
    "Rust": "Rust",
    "Spectoria_Brown_Spot": "Spectoria_Brown_Spot",
    "frog_eye": "frog_eye",
    "mosaic": "mosaic",
}

UAV_TO_KB = {
    "Healthy": "Healthy",
    "Rust": "Rust",
    "Semilooper_Pest_Attack": "Caterpillar and Semilooper Pest Attack",
    "Soyabean_Mosaic": "mosaic",
}


class LatestFrameCapture:
    """Bounded 1-slot threaded video reader that drops stale frames to minimize latency."""

    def __init__(self, source=0, pace_file=True):
        self.source = source
        self.is_file = isinstance(source, str) and os.path.isfile(source)
        self.pace_file = pace_file and self.is_file
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 20.0
        self.frame_interval = 1.0 / max(1.0, min(src_fps, 60.0))
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_ts = 0.0
        self.stopped = False
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)

    def start(self):
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video/camera source: {self.source}")
        self.thread.start()
        return self

    def _reader_loop(self):
        while not self.stopped:
            t_loop = time.perf_counter()
            ok, frame = self.cap.read()
            if not ok:
                # Reconnect if RTSP/stream drops, or stop on finite video
                if isinstance(self.source, str) and self.source.startswith(("rtsp://", "http://", "udp://")):
                    time.sleep(0.2)
                    self.cap.open(self.source)
                    continue
                self.stopped = True
                break
            with self.lock:
                self.latest_frame = frame
                self.latest_ts = time.perf_counter()
            if self.pace_file:
                rem = self.frame_interval - (time.perf_counter() - t_loop)
                if rem > 0:
                    time.sleep(rem)

    def read(self):
        with self.lock:
            if self.latest_frame is None:
                return None, 0.0
            frame = self.latest_frame
            self.latest_frame = None
            return frame, self.latest_ts

    def stop(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


class SimpleIoUTracker:
    """Lightweight, zero-dependency IoU multi-object tracker for real-time video."""

    def __init__(self, iou_thresh=0.25, max_lost=8):
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.reset()

    def reset(self):
        self.next_id = 1
        self.tracks = {}  # tid -> {"bbox": [x1,y1,x2,y2], "lost": int}

    @staticmethod
    def _iou_matrix(boxes_a, boxes_b):
        ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
        bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
        ix1 = np.maximum(ax1, bx1)
        iy1 = np.maximum(ay1, by1)
        ix2 = np.minimum(ax2, bx2)
        iy2 = np.minimum(ay2, by2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
        area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
        union = area_a + area_b - inter
        return np.where(union > 0, inter / union, 0.0)

    def update(self, det_boxes):
        if len(det_boxes) == 0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]
            return []

        assigned_ids = [-1] * len(det_boxes)
        if self.tracks:
            tids = list(self.tracks.keys())
            tboxes = np.array([self.tracks[t]["bbox"] for t in tids], dtype=np.float32)
            ious = self._iou_matrix(det_boxes.astype(np.float32), tboxes)

            used_dets, used_trks = set(), set()
            # Greedy match highest IoU pairs above threshold
            flat_order = np.argsort(-ious, axis=None)
            n_trks = len(tids)
            for idx in flat_order:
                d_i, t_j = divmod(int(idx), n_trks)
                if ious[d_i, t_j] < self.iou_thresh:
                    break
                if d_i in used_dets or t_j in used_trks:
                    continue
                tid = tids[t_j]
                assigned_ids[d_i] = tid
                self.tracks[tid]["bbox"] = det_boxes[d_i].tolist()
                self.tracks[tid]["lost"] = 0
                used_dets.add(d_i)
                used_trks.add(t_j)

            for t_j, tid in enumerate(tids):
                if t_j not in used_trks:
                    self.tracks[tid]["lost"] += 1
                    if self.tracks[tid]["lost"] > self.max_lost:
                        del self.tracks[tid]

        for d_i in range(len(det_boxes)):
            if assigned_ids[d_i] == -1:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"bbox": det_boxes[d_i].tolist(), "lost": 0}
                assigned_ids[d_i] = tid

        return assigned_ids


class TrackSmoother:
    """Smooths per-track disease predictions across N frames and deduplicates spray alerts."""

    def __init__(self, window_size=7, min_hits=3):
        self.window_size = window_size
        self.min_hits = min_hits
        self.history = defaultdict(lambda: deque(maxlen=window_size))
        self.alerted_tracks = set()

    def update(self, track_id, cls_name, conf):
        if track_id is None or track_id < 0:
            return cls_name, conf, False
        self.history[track_id].append((cls_name, conf))
        votes = defaultdict(list)
        for c, p in self.history[track_id]:
            votes[c].append(p)

        best_cls = max(votes.keys(), key=lambda k: (len(votes[k]), sum(votes[k])))
        best_count = len(votes[best_cls])
        mean_conf = float(np.mean(votes[best_cls]))

        is_new_alert = False
        if best_cls != "Healthy" and best_count >= self.min_hits and track_id not in self.alerted_tracks:
            self.alerted_tracks.add(track_id)
            is_new_alert = True

        return best_cls, mean_conf, is_new_alert


class TwoStageSoybeanEngine:
    """Real-time Option A 2-Stage Soybean Detector + Batched Classifier."""

    def __init__(
        self,
        stage1_path=None,
        stage2_path=None,
        stage2_meta_path=DEFAULT_STAGE2_META,
        det_imgsz=512,
        cls_imgsz=224,
        det_conf=0.25,
        healthy_skip_conf=0.70,
    ):
        self.det_imgsz = det_imgsz
        self.cls_imgsz = cls_imgsz
        self.det_conf = det_conf
        self.healthy_skip_conf = healthy_skip_conf
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if stage1_path is None:
            stage1_path = DEFAULT_STAGE1_TS if os.path.exists(DEFAULT_STAGE1_TS) else DEFAULT_STAGE1_PT
        if not os.path.exists(stage1_path):
            raise FileNotFoundError(f"Stage 1 model not found: {stage1_path}")

        self.detector = YOLO(stage1_path, task="detect")

        # Load Stage 2 class metadata
        if os.path.exists(stage2_meta_path):
            with open(stage2_meta_path, "r") as f:
                meta = json.load(f)
            self.class_names = meta["class_names"]
            self.cls_imgsz = int(meta.get("img_size", cls_imgsz))
        else:
            self.class_names = sorted(CANONICAL_TO_KB.keys())

        if stage2_path is None:
            stage2_path = DEFAULT_STAGE2_TS if os.path.exists(DEFAULT_STAGE2_TS) else DEFAULT_STAGE2_PT
        if not os.path.exists(stage2_path):
            raise FileNotFoundError(f"Stage 2 model not found: {stage2_path}")

        self.is_torchscript_cls = stage2_path.endswith(".torchscript")
        if self.is_torchscript_cls:
            self.classifier = torch.jit.load(stage2_path, map_location=self.device)
            self.classifier.eval()
        else:
            from train_stage2_classifier import build_classifier_model
            ckpt = torch.load(stage2_path, map_location=self.device, weights_only=False)
            self.class_names = ckpt.get("class_names", self.class_names)
            self.classifier = build_classifier_model(len(self.class_names)).to(self.device)
            self.classifier.load_state_dict(ckpt["model_state_dict"])
            self.classifier.eval()

        self.rec_engine = PesticideRecommendationEngine()
        self.tracker = SimpleIoUTracker(iou_thresh=0.25, max_lost=8)
        self.smoother = TrackSmoother(window_size=7, min_hits=3)

    def _classify_crops_batch(self, crops_bgr):
        if not crops_bgr:
            return []
        batch = []
        for crop in crops_bgr:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.cls_imgsz, self.cls_imgsz), interpolation=cv2.INTER_LINEAR)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            batch.append(tensor)

        x = torch.stack(batch, dim=0).to(self.device)
        with torch.no_grad():
            out = self.classifier(x)
            if isinstance(out, (tuple, list)):
                # Ultralytics Classify.eval() returns (softmax_probs, raw_logits)
                probs = out[0]
            else:
                probs = torch.softmax(out, dim=1)
            confs, idxs = torch.max(probs, dim=1)

        results = []
        for c_idx, p in zip(idxs.cpu().tolist(), confs.cpu().tolist()):
            results.append((self.class_names[c_idx], float(p)))
        return results

    def infer_frame(self, frame_bgr, use_tracker=False):
        t0 = time.perf_counter()
        ih, iw = frame_bgr.shape[:2]

        det_res = self.detector.predict(frame_bgr, imgsz=self.det_imgsz, conf=self.det_conf, verbose=False)[0]
        t_det = time.perf_counter()
        boxes = det_res.boxes

        detections = []
        crop_indices = []
        crops_to_classify = []

        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            id_arr = self.tracker.update(xyxy_arr) if use_tracker else [-1] * len(boxes)
        else:
            if use_tracker:
                self.tracker.update(np.empty((0, 4), dtype=np.float32))
            xyxy_arr = cls_arr = conf_arr = id_arr = []

        if len(xyxy_arr) > 0:

            for idx, (box, s1_cls, s1_conf, tid) in enumerate(zip(xyxy_arr, cls_arr, conf_arr, id_arr)):
                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(iw, x2), min(ih, y2)

                # Fast-path: confident Healthy leaf skips Stage 2 to save edge compute
                if s1_cls == 0 and s1_conf >= self.healthy_skip_conf:
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "track_id": int(tid),
                        "stage1_label": "Healthy",
                        "disease": "Healthy",
                        "confidence": round(float(s1_conf) * 100.0, 1),
                        "new_alert": False,
                    })
                else:
                    # Add 8% padding around box for Stage 2 classifier context
                    bw, bh = x2 - x1, y2 - y1
                    px, py = int(bw * 0.08), int(bh * 0.08)
                    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                    cx2, cy2 = min(iw, x2 + px), min(ih, y2 + py)
                    crop = frame_bgr[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        continue
                    crop_indices.append(len(detections))
                    crops_to_classify.append(crop)
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "track_id": int(tid),
                        "stage1_label": "Healthy" if s1_cls == 0 else "Diseased",
                        "disease": "Pending",
                        "confidence": round(float(s1_conf) * 100.0, 1),
                        "new_alert": False,
                    })

        # Single batched pass through Stage 2 classifier for all candidate boxes
        if crops_to_classify:
            cls_preds = self._classify_crops_batch(crops_to_classify)
            for det_idx, (cname, cprob) in zip(crop_indices, cls_preds):
                tid = detections[det_idx]["track_id"]
                if use_tracker:
                    smooth_cls, smooth_prob, new_alert = self.smoother.update(tid, cname, cprob)
                else:
                    smooth_cls, smooth_prob, new_alert = cname, cprob, (cname != "Healthy")
                detections[det_idx]["disease"] = CANONICAL_TO_KB.get(smooth_cls, smooth_cls)
                detections[det_idx]["confidence"] = round(smooth_prob * 100.0, 1)
                detections[det_idx]["new_alert"] = new_alert

        t_end = time.perf_counter()
        return {
            "detections": detections,
            "timings_ms": {
                "stage1_detect": round((t_det - t0) * 1000.0, 2),
                "stage2_classify": round((t_end - t_det) * 1000.0, 2),
                "total": round((t_end - t0) * 1000.0, 2),
            },
        }

    def annotate_frame(self, frame_bgr, result):
        vis = frame_bgr.copy()
        for det in result["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            disease = det["disease"]
            conf = det["confidence"]
            tid = det["track_id"]
            is_healthy = disease == "Healthy"
            color = (46, 204, 113) if is_healthy else (0, 69, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            id_prefix = f"ID:{tid} " if tid >= 0 else ""
            label = f"{id_prefix}{disease} {conf:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(vis, label, (x1 + 3, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        ms = result["timings_ms"]["total"]
        fps = 1000.0 / ms if ms > 0 else 0.0
        hud = f"Option A 2-Stage | {fps:.1f} FPS ({ms:.1f} ms) | ROIs: {len(result['detections'])}"
        cv2.putText(vis, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        return vis


class UAVAerialTileEngine:
    """Real-Time 4K/Aerial UAV Tiled Disease Engine powered by ExG canopy filtering + YOLOv8n-cls."""

    def __init__(
        self,
        model_path=None,
        meta_path=DEFAULT_UAV_META,
        cls_imgsz=224,
        min_veg_fraction=0.35,
        tile_conf_thresh=0.45,
    ):
        self.cls_imgsz = cls_imgsz
        self.min_veg_fraction = min_veg_fraction
        self.tile_conf_thresh = tile_conf_thresh
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.class_names = meta["class_names"]
            self.cls_imgsz = int(meta.get("img_size", cls_imgsz))
        else:
            self.class_names = sorted(UAV_TO_KB.keys())

        if model_path is None:
            model_path = DEFAULT_UAV_TS if os.path.exists(DEFAULT_UAV_TS) else DEFAULT_UAV_PT
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"UAV classifier model not found: {model_path}")

        if model_path.endswith(".torchscript"):
            self.classifier = torch.jit.load(model_path, map_location=self.device)
            self.classifier.eval()
        else:
            from train_uav_classifier import build_uav_classifier
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            self.class_names = ckpt.get("class_names", self.class_names)
            self.classifier = build_uav_classifier(len(self.class_names)).to(self.device)
            self.classifier.load_state_dict(ckpt["model_state_dict"])
            self.classifier.eval()

        self.rec_engine = PesticideRecommendationEngine()
        self.tracker = SimpleIoUTracker(iou_thresh=0.30, max_lost=8)
        self.smoother = TrackSmoother(window_size=7, min_hits=3)

    @staticmethod
    def _fast_veg_fraction(tile_bgr):
        small = cv2.resize(tile_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        b = small[:, :, 0].astype(np.int16)
        g = small[:, :, 1].astype(np.int16)
        r = small[:, :, 2].astype(np.int16)
        exg = (2 * g) - r - b
        return float(np.mean((exg > 18) & (g > r) & (g >= b)))

    def _grid_for_resolution(self, iw, ih):
        max_dim = max(iw, ih)
        if max_dim >= 2400:
            return 5, 3
        if max_dim >= 1100:
            return 4, 2
        return 2, 2

    def infer_frame(self, frame_bgr, use_tracker=False):
        t0 = time.perf_counter()
        ih, iw = frame_bgr.shape[:2]
        cols, rows = self._grid_for_resolution(iw, ih)
        tw, th = max(1, iw // cols), max(1, ih // rows)

        veg_tiles = []
        fallback_tiles = []
        for r_i in range(rows):
            for c_i in range(cols):
                x1, y1 = c_i * tw, r_i * th
                x2, y2 = (iw if c_i == cols - 1 else x1 + tw), (ih if r_i == rows - 1 else y1 + th)
                tile = frame_bgr[y1:y2, x1:x2]
                vf = self._fast_veg_fraction(tile)
                item = (vf, [x1, y1, x2, y2], tile)
                fallback_tiles.append(item)
                if vf >= self.min_veg_fraction:
                    veg_tiles.append(item)

        if not veg_tiles:
            fallback_tiles.sort(key=lambda x: -x[0])
            veg_tiles = fallback_tiles[:4]
        elif len(veg_tiles) > 10:
            veg_tiles.sort(key=lambda x: -x[0])
            veg_tiles = veg_tiles[:10]

        t_prep = time.perf_counter()

        batch = []
        for _, _, tile in veg_tiles:
            rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.cls_imgsz, self.cls_imgsz), interpolation=cv2.INTER_LINEAR)
            batch.append(torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0)

        x = torch.stack(batch, dim=0).to(self.device)
        with torch.no_grad():
            out = self.classifier(x)
            probs = out[0] if isinstance(out, (tuple, list)) else torch.softmax(out, dim=1)
            confs, idxs = torch.max(probs, dim=1)

        mean_probs = probs.mean(dim=0)
        frame_cls_idx = int(torch.argmax(mean_probs).item())
        frame_cls_raw = self.class_names[frame_cls_idx]
        frame_conf = float(mean_probs[frame_cls_idx].item()) * 100.0

        tile_preds = list(zip(veg_tiles, idxs.cpu().tolist(), confs.cpu().tolist()))
        diseased_boxes = []
        diseased_meta = []
        healthy_tiles = []

        for (_, bbox, _), c_idx, p in tile_preds:
            raw_cls = self.class_names[c_idx]
            if raw_cls != "Healthy" and p >= self.tile_conf_thresh:
                diseased_boxes.append(bbox)
                diseased_meta.append((bbox, raw_cls, float(p)))
            else:
                healthy_tiles.append((bbox, raw_cls, float(p)))

        detections = []
        if diseased_boxes:
            box_arr = np.array(diseased_boxes, dtype=np.float32)
            id_arr = self.tracker.update(box_arr) if use_tracker else [-1] * len(diseased_boxes)
            for (bbox, raw_cls, p), tid in zip(diseased_meta, id_arr):
                if use_tracker:
                    smooth_cls, smooth_prob, new_alert = self.smoother.update(tid, raw_cls, p)
                else:
                    smooth_cls, smooth_prob, new_alert = raw_cls, p, True
                detections.append({
                    "bbox": bbox,
                    "track_id": int(tid),
                    "stage1_label": "AerialTile",
                    "disease": UAV_TO_KB.get(smooth_cls, smooth_cls),
                    "confidence": round(smooth_prob * 100.0, 1),
                    "new_alert": new_alert,
                })
        else:
            if use_tracker:
                self.tracker.update(np.empty((0, 4), dtype=np.float32))
            if healthy_tiles:
                # Emit top-confidence Healthy tile summary so frame is reported cleanly
                best_h = max(healthy_tiles, key=lambda t: t[2])
                detections.append({
                    "bbox": best_h[0],
                    "track_id": -1,
                    "stage1_label": "AerialTile",
                    "disease": "Healthy",
                    "confidence": round(frame_conf, 1),
                    "new_alert": False,
                })

        t_end = time.perf_counter()
        return {
            "detections": detections,
            "frame_diagnosis": UAV_TO_KB.get(frame_cls_raw, frame_cls_raw),
            "frame_confidence": round(frame_conf, 1),
            "tiles_evaluated": len(veg_tiles),
            "timings_ms": {
                "stage1_detect": round((t_prep - t0) * 1000.0, 2),
                "stage2_classify": round((t_end - t_prep) * 1000.0, 2),
                "total": round((t_end - t0) * 1000.0, 2),
            },
        }

    def annotate_frame(self, frame_bgr, result):
        vis = frame_bgr.copy()
        ih, iw = vis.shape[:2]
        scale = max(0.85, min(iw / 1280.0, 2.0))
        thickness = max(2, int(2 * scale))
        font_scale = 0.55 * scale
        hud_h = int(42 * scale)

        short_names = {
            "Caterpillar and Semilooper Pest Attack": "Semilooper Pest",
            "Spectoria_Brown_Spot": "Brown Spot",
            "mosaic": "Soybean Mosaic",
        }

        for det in result["detections"]:
            x1, y1, x2, y2 = det["bbox"]
            disease = det["disease"]
            conf = det["confidence"]
            tid = det["track_id"]
            if disease == "Healthy":
                color = (46, 204, 113)
            elif disease == "Rust":
                color = (0, 69, 255)
            elif "Semilooper" in disease or "Caterpillar" in disease:
                color = (0, 165, 255)
            else:
                color = (220, 60, 200)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
            disp_name = short_names.get(disease, disease)
            id_prefix = f"#{tid} " if tid >= 0 else ""
            label = f"{id_prefix}{disp_name} {conf:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, int(scale)))
            pad_y = int(8 * scale)
            # Place label inside tile top-left if near HUD bar so labels never overlap HUD
            ly1 = y1 + (hud_h if y1 < hud_h else 0)
            ly2 = min(ih, ly1 + th + pad_y)
            lx2 = min(iw, x1 + tw + 10)
            cv2.rectangle(vis, (x1, ly1), (lx2, ly2), color, -1)
            cv2.putText(vis, label, (x1 + 5, ly2 - int(4 * scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), max(1, int(scale)))

        # Clean semi-opaque top HUD bar that always fits width
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (iw, hud_h), (12, 20, 15), -1)
        vis = cv2.addWeighted(overlay, 0.78, vis, 0.22, 0)

        ms = result["timings_ms"]["total"]
        fps = 1000.0 / ms if ms > 0 else 0.0
        diag = short_names.get(result.get("frame_diagnosis", ""), result.get("frame_diagnosis", ""))
        hud = f"UAV Aerial | {diag} ({result.get('frame_confidence', 0)}%) | {fps:.1f} FPS ({ms:.1f} ms)"
        hud_scale = min(0.68 * scale, (iw - 24) / max(1, len(hud) * 16.0))
        cv2.putText(vis, hud, (12, int(hud_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (0, 255, 220), max(1, int(2 * scale)))
        return vis


def run_stream(source=0, max_frames=None, save_video=None, mode="auto"):
    if mode == "uav":
        engine = UAVAerialTileEngine()
    else:
        engine = TwoStageSoybeanEngine()
    cap = LatestFrameCapture(source).start()
    writer = None
    processed = 0

    print(f"Streaming started (mode={mode}) from source={source} ...")
    try:
        while True:
            frame, _ = cap.read()
            if frame is None:
                if cap.stopped:
                    break
                time.sleep(0.01)
                continue

            res = engine.infer_frame(frame, use_tracker=True)
            vis = engine.annotate_frame(frame, res)

            for d in res["detections"]:
                if d["new_alert"]:
                    rec = engine.rec_engine.get_recommendation(d["disease"])
                    print(
                        f"[ALERT Track #{d['track_id']}] {d['disease']} ({d['confidence']}%) -> "
                        f"Spray: {rec.get('recommended_pesticide')} ({rec.get('dosage_per_ha')}/ha)"
                    )

            if save_video:
                if writer is None:
                    h, w = vis.shape[:2]
                    writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
                writer.write(vis)

            processed += 1
            if max_frames and processed >= max_frames:
                break
    finally:
        cap.stop()
        if writer is not None:
            writer.release()
    print(f"Stream stopped after {processed} processed frames.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Real-Time Drone Soybean Disease Pipeline")
    parser.add_argument("--source", default="0", help="Camera index (0), RTSP/UDP URL, or video path")
    parser.add_argument("--mode", default="option_a", choices=["option_a", "uav"])
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save-video", default=None)
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_stream(source=src, max_frames=args.max_frames, save_video=args.save_video, mode=args.mode)
