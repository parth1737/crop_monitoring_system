"""
app.py - Single-Command Launch Web Server for Soybean Disease AI System
======================================================================
Supports both:
  1. 5-Slot Batch Image Diagnosis (2-Panel Bounding Box + Prescription Card)
  2. Real-Time Drone Video Streaming (Option A 2-Stage + ByteTrack + MJPEG Telemetry)

Usage:
    python app.py
"""

import os
import sys
import glob
import uuid
import time
import threading
import traceback
from collections import deque
from threading import Timer
import webbrowser
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO
from recommendation_engine import PesticideRecommendationEngine
from report_utils import render_2panel_report, render_capture_csv_report, render_capture_html_report
from drone_realtime_pipeline import TwoStageSoybeanEngine, UAVAerialTileEngine, LatestFrameCapture

MODEL_PATH = os.path.join(BASE_DIR, "outputs", "best.pt")
STAGE1_TS = os.path.join(BASE_DIR, "outputs", "stage1_det_best.torchscript")
STAGE1_PT = os.path.join(BASE_DIR, "outputs", "stage1_det_best.pt")
STAGE2_TS = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.torchscript")
STAGE2_PT = os.path.join(BASE_DIR, "outputs", "stage2_cls_best.pt")
UAV_TS = os.path.join(BASE_DIR, "outputs", "uav_cls_best.torchscript")
UAV_PT = os.path.join(BASE_DIR, "outputs", "uav_cls_best.pt")
SIM_VIDEO_PATH = os.path.join(BASE_DIR, "outputs", "simulated_uav_drone_flight.mp4")

STATIC_OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
STATIC_UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
CAPTURE_DIR = os.path.join(STATIC_OUTPUT_DIR, "captures")
os.makedirs(STATIC_OUTPUT_DIR, exist_ok=True)
os.makedirs(STATIC_UPLOAD_DIR, exist_ok=True)
os.makedirs(CAPTURE_DIR, exist_ok=True)
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB max drone video upload

print("=" * 70)
print("🌾 INITIALIZING SOYBEAN DISEASE DETECTION WEB SERVER...")
print("=" * 70)

rec_engine = PesticideRecommendationEngine()
baseline_model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
option_a_engine = None
uav_engine = None


def get_option_a_engine():
    """Lazy-loads Option A 2-stage engine when Stage 1 & Stage 2 artifacts exist."""
    global option_a_engine
    if option_a_engine is not None:
        return option_a_engine
    has_s1 = os.path.exists(STAGE1_TS) or os.path.exists(STAGE1_PT)
    has_s2 = os.path.exists(STAGE2_TS) or os.path.exists(STAGE2_PT)
    if has_s1 and has_s2:
        try:
            option_a_engine = TwoStageSoybeanEngine()
            print("✅ Loaded Option A 2-Stage Engine (Close-Up Detector + Classifier)")
        except Exception as e:
            print(f"⚠️ Could not initialize Option A engine: {e}")
    return option_a_engine


def get_uav_engine():
    """Lazy-loads UAV 4K Tiled Classifier when uav_cls_best artifacts exist."""
    global uav_engine
    if uav_engine is not None:
        return uav_engine
    if os.path.exists(UAV_TS) or os.path.exists(UAV_PT):
        try:
            uav_engine = UAVAerialTileEngine()
            print("✅ Loaded UAV 4K Aerial Canopy Engine (ExG Tiled Classifier)")
        except Exception as e:
            print(f"⚠️ Could not initialize UAV Aerial engine: {e}")
    return uav_engine


def select_engine_for_frame(frame_bgr, mode="auto"):
    """Selects UAV Aerial Tiled Engine or Close-Up Option A Engine based on mode or resolution."""
    uav = get_uav_engine()
    opt_a = get_option_a_engine()
    if mode == "uav":
        return uav or opt_a
    if mode == "option_a":
        return opt_a or uav
    # Auto mode: wide/HD/4K drone scenes route to UAV Tiled Engine
    if frame_bgr is not None and uav is not None:
        ih, iw = frame_bgr.shape[:2]
        if iw >= 1100 or (iw / max(ih, 1)) >= 1.55:
            return uav
    return opt_a or uav


get_option_a_engine()
get_uav_engine()
if baseline_model is None and option_a_engine is None and uav_engine is None:
    print(f"❌ ERROR: No trained model found in '{os.path.join(BASE_DIR, 'outputs')}'!")
    sys.exit(1)
print("✅ AI Models & Recommendation Engine ready!\n")


def sanitize_json(obj):
    """Recursively converts NumPy data types into standard Python types."""
    if isinstance(obj, (np.int64, np.int32, np.int16, np.int8, np.integer)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    elif isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_json(i) for i in obj]
    return obj


def ensure_simulated_drone_video():
    """Creates a looping 720p aerial UAV flight video from real sequential UAV_Crop_datasets frames."""
    if os.path.exists(SIM_VIDEO_PATH):
        return SIM_VIDEO_PATH

    import json as _json
    manifest_p = os.path.join(BASE_DIR, "dataset_uav_tiles", "split_manifest.json")
    chosen_frames = []

    if os.path.exists(manifest_p):
        with open(manifest_p, "r") as f:
            manifest = _json.load(f)
        by_cls = {}
        for item in manifest.get("test", []):
            by_cls.setdefault(item["class_name"], []).append(item["source_path"])
        # Pick up to 18 sequential unseen frames per class across all 4 UAV classes
        for cname in ["Healthy", "Rust", "Semilooper_Pest_Attack", "Soyabean_Mosaic"]:
            for p in by_cls.get(cname, [])[:18]:
                if os.path.exists(p):
                    chosen_frames.append(p)

    # Fallback directly to UAV_Crop_datasets folders if manifest unavailable
    if not chosen_frames:
        uav_root = os.path.join(BASE_DIR, "UAV_Crop_datasets")
        for folder in ["Healthy_Soyabean", "rust", "Soyabean Semilooper_Pest_Attack", "Soyabean_Mosaic"]:
            fdir = os.path.join(uav_root, folder)
            if os.path.isdir(fdir):
                files = sorted(glob.glob(os.path.join(fdir, "*.jpg")))[:18]
                chosen_frames.extend(files)

    if not chosen_frames:
        raise FileNotFoundError("No UAV frames found in UAV_Crop_datasets to generate flight video.")

    w, h = 1280, 720
    writer = cv2.VideoWriter(SIM_VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w, h))
    for p in chosen_frames:
        im = cv2.imread(p)
        if im is None:
            continue
        im_r = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        # Write 2 frames per source photo so each canopy segment stays smooth (~6s loop)
        writer.write(im_r)
        writer.write(im_r)
    writer.release()
    return SIM_VIDEO_PATH


class DroneStreamService:
    """Manages real-time capture, uploaded video detection, and MJPEG frame broadcasting."""

    def __init__(self):
        self.lock = threading.Lock()
        self.capture_lock = threading.Lock()
        self.running = False
        self.source_label = ""
        self.last_source_args = None
        self.cap = None
        self.worker = None
        self.latest_jpeg = None
        self.latest_frame_bundle = None
        self.startup_error = None
        self.capture_cfg = {
            "interval_enabled": False,
            "interval_sec": 3.0,
            "on_disease_enabled": False,
            "disease_cooldown_sec": 2.5,
        }
        self.captured_items = []
        self.capture_seq = 0
        self.capture_session_source = ""
        self.telemetry = self._empty_telemetry()
        self.alerts_ring = deque(maxlen=25)

    @staticmethod
    def _empty_telemetry():
        return {
            "running": False,
            "completed": False,
            "source": "",
            "fps": 0.0,
            "stage1_ms": 0.0,
            "stage2_ms": 0.0,
            "total_ms": 0.0,
            "frames_processed": 0,
            "total_frames": 0,
            "active_tracks": 0,
            "annotated_video_url": None,
            "disease_summary": [],
            "alerts": [],
            "capture_config": {
                "interval_enabled": False,
                "interval_sec": 3.0,
                "on_disease_enabled": False,
                "disease_cooldown_sec": 2.5,
            },
            "capture_count": 0,
            "capture_summary": {
                "total_captures": 0,
                "infected_captures": 0,
                "healthy_captures": 0,
                "unique_disease_count": 0,
                "disease_breakdown": [],
            },
            "latest_captures": [],
        }

    def start(self, source_str="demo", display_name=None, loop_override=None, save_annotated=False, mode="auto"):
        self.stop()
        if get_option_a_engine() is None and get_uav_engine() is None:
            raise RuntimeError("No trained Option A or UAV models are ready yet.")

        self.alerts_ring.clear()
        self.latest_jpeg = None
        self.latest_frame_bundle = None
        self.startup_error = None

        is_uploaded_file = False
        if not source_str or source_str == "demo":
            actual_source = ensure_simulated_drone_video()
            self.source_label = display_name or "Simulated Drone Flight (MP4)"
            loop_video = True if loop_override is None else loop_override
        elif isinstance(source_str, str) and source_str.isdigit():
            actual_source = int(source_str)
            self.source_label = display_name or f"Webcam / Camera Device #{actual_source}"
            loop_video = False
        else:
            actual_source = source_str
            self.source_label = display_name or os.path.basename(str(source_str))
            is_uploaded_file = os.path.isfile(str(source_str))
            loop_video = (is_uploaded_file if loop_override is None else loop_override)

        self.last_source_args = (source_str, display_name, loop_override, save_annotated, mode)

        out_video_url = None
        out_video_path = None
        if save_annotated:
            out_name = f"annotated_{uuid.uuid4().hex[:8]}.mp4"
            out_video_path = os.path.join(STATIC_OUTPUT_DIR, out_name)
            out_video_url = f"/static/outputs/{out_name}"

        with self.capture_lock:
            self.capture_session_source = self.source_label

        with self.lock:
            self.telemetry = self._empty_telemetry()
            self.telemetry["running"] = True
            self.telemetry["source"] = self.source_label
            self.telemetry["annotated_video_url"] = out_video_url
        self._refresh_capture_telemetry()

        ready_evt = threading.Event()
        self.running = True
        self.worker = threading.Thread(
            target=self._run_loop,
            args=(actual_source, loop_video, is_uploaded_file, out_video_path, out_video_url, mode, ready_evt),
            daemon=True,
        )
        self.worker.start()
        ready_evt.wait(timeout=6.0)
        if self.startup_error:
            err_msg = self.startup_error
            self.stop()
            raise RuntimeError(err_msg)

    def _run_loop(self, actual_source, loop_video, is_uploaded_file, out_video_path, out_video_url, mode, ready_evt):
        seq_cap = None
        live_cap = None
        writer = None
        engine = None
        total_frames = 0
        frames_processed = 0
        disease_counts = {}  # disease -> {"count": int, "max_conf": float}
        completed_cleanly = False
        last_interval_capture = 0.0
        last_disease_capture = 0.0

        try:
            if is_uploaded_file:
                seq_cap = cv2.VideoCapture(actual_source)
                if not seq_cap.isOpened():
                    raise RuntimeError(f"Could not open video file: {actual_source}")
                total_frames = int(seq_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                src_fps = float(seq_cap.get(cv2.CAP_PROP_FPS) or 20.0)
                src_fps = max(5.0, min(src_fps, 60.0))
            else:
                live_cap = LatestFrameCapture(actual_source).start()
                self.cap = live_cap
                src_fps = 20.0
            ready_evt.set()

            while self.running:
                if seq_cap is not None:
                    ok_read, frame = seq_cap.read()
                    if not ok_read:
                        if loop_video and self.running:
                            seq_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        completed_cleanly = True
                        break
                else:
                    frame, _ = live_cap.read()
                    if frame is None:
                        if live_cap.stopped:
                            if loop_video and self.running:
                                live_cap.stop()
                                live_cap = LatestFrameCapture(actual_source).start()
                                self.cap = live_cap
                                continue
                            completed_cleanly = True
                            break
                        time.sleep(0.01)
                        continue

                if engine is None:
                    engine = select_engine_for_frame(frame, mode)
                    engine.tracker.reset()
                    engine.smoother.history.clear()
                    engine.smoother.alerted_tracks.clear()

                res = engine.infer_frame(frame, use_tracker=True)
                vis = engine.annotate_frame(frame, res)
                frames_processed += 1

                if out_video_path is not None:
                    if writer is None:
                        vh, vw = vis.shape[:2]
                        writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (vw, vh))
                    writer.write(vis)

                ok_jpg, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])

                with self.capture_lock:
                    cap_cfg = dict(self.capture_cfg)

                now_mono = time.monotonic()
                has_disease = any(d["disease"] != "Healthy" for d in res["detections"])
                has_new_disease_alert = any(
                    d["disease"] != "Healthy" and d.get("new_alert") for d in res["detections"]
                )
                timer_due = cap_cfg["interval_enabled"] and (now_mono - last_interval_capture >= cap_cfg["interval_sec"])
                disease_due = cap_cfg["on_disease_enabled"] and has_disease and (
                    has_new_disease_alert or (now_mono - last_disease_capture >= cap_cfg["disease_cooldown_sec"])
                )

                if timer_due and disease_due:
                    self._save_capture(vis, res, engine, "Timer + Disease", self.source_label)
                    last_interval_capture = now_mono
                    last_disease_capture = now_mono
                elif disease_due:
                    self._save_capture(vis, res, engine, "Disease Detected", self.source_label)
                    last_disease_capture = now_mono
                elif timer_due:
                    self._save_capture(vis, res, engine, f"Timer ({cap_cfg['interval_sec']:g}s)", self.source_label)
                    last_interval_capture = now_mono

                for det in res["detections"]:
                    d_name = det["disease"]
                    d_conf = float(det["confidence"])
                    if d_name != "Healthy":
                        entry = disease_counts.setdefault(d_name, {"detections": 0, "max_conf": 0.0})
                        entry["detections"] += 1
                        if d_conf > entry["max_conf"]:
                            entry["max_conf"] = d_conf
                    if det["new_alert"]:
                        rec = rec_engine.get_recommendation(d_name)
                        self.alerts_ring.appendleft({
                            "track_id": det["track_id"],
                            "disease": d_name,
                            "confidence": det["confidence"],
                            "pesticide": rec.get("recommended_pesticide"),
                            "dosage": f"{rec.get('dosage_per_ha')} / ha",
                            "timestamp": time.strftime("%H:%M:%S"),
                        })

                summary_list = []
                for d_name, info in sorted(disease_counts.items(), key=lambda kv: -kv[1]["detections"]):
                    rec = rec_engine.get_recommendation(d_name)
                    summary_list.append({
                        "disease": d_name,
                        "detections": info["detections"],
                        "max_conf": round(info["max_conf"], 1),
                        "pesticide": rec.get("recommended_pesticide"),
                        "dosage": f"{rec.get('dosage_per_ha')} / ha",
                    })

                cap_report = self.get_complete_capture_report()
                ms = res["timings_ms"]["total"]
                fps = round(1000.0 / ms, 1) if ms > 0 else 0.0
                with self.lock:
                    self.latest_frame_bundle = (vis, res, engine)
                    if ok_jpg:
                        self.latest_jpeg = jpg.tobytes()
                    self.telemetry = sanitize_json({
                        "running": self.running,
                        "completed": False,
                        "source": self.source_label,
                        "fps": fps,
                        "stage1_ms": res["timings_ms"]["stage1_detect"],
                        "stage2_ms": res["timings_ms"]["stage2_classify"],
                        "total_ms": ms,
                        "frames_processed": frames_processed,
                        "total_frames": total_frames,
                        "active_tracks": len(res["detections"]),
                        "annotated_video_url": out_video_url if writer is not None else None,
                        "disease_summary": summary_list,
                        "alerts": list(self.alerts_ring),
                        "capture_config": cap_cfg,
                        "capture_count": cap_report["total_captures"],
                        "capture_summary": {
                            "total_captures": cap_report["total_captures"],
                            "infected_captures": cap_report["infected_captures"],
                            "healthy_captures": cap_report["healthy_captures"],
                            "unique_disease_count": cap_report["unique_disease_count"],
                            "disease_breakdown": cap_report["disease_breakdown"],
                        },
                        "latest_captures": list(reversed(cap_report["captures"]))[:30],
                    })
                if loop_video:
                    time.sleep(0.03)
        except Exception as e:
            print(f"Drone stream error: {e}")
            if not ready_evt.is_set():
                self.startup_error = str(e)
                ready_evt.set()
        finally:
            if not ready_evt.is_set():
                ready_evt.set()
            if seq_cap is not None:
                seq_cap.release()
            if live_cap is not None:
                live_cap.stop()
            if writer is not None:
                writer.release()
            with self.lock:
                self.running = False
                self.telemetry["running"] = False
                self.telemetry["completed"] = completed_cleanly
                if out_video_path and os.path.exists(out_video_path):
                    self.telemetry["annotated_video_url"] = out_video_url

    def configure_capture(self, interval_enabled=None, interval_sec=None, on_disease_enabled=None, disease_cooldown_sec=None):
        with self.capture_lock:
            if interval_enabled is not None:
                self.capture_cfg["interval_enabled"] = bool(interval_enabled)
            if interval_sec is not None:
                try:
                    val = float(interval_sec)
                except (TypeError, ValueError):
                    val = 3.0
                self.capture_cfg["interval_sec"] = max(0.5, min(val, 3600.0))
            if on_disease_enabled is not None:
                self.capture_cfg["on_disease_enabled"] = bool(on_disease_enabled)
            if disease_cooldown_sec is not None:
                try:
                    cd = float(disease_cooldown_sec)
                except (TypeError, ValueError):
                    cd = 2.5
                self.capture_cfg["disease_cooldown_sec"] = max(0.5, min(cd, 300.0))
            cfg = dict(self.capture_cfg)
        with self.lock:
            self.telemetry["capture_config"] = cfg
        return cfg

    def _save_capture(self, vis_img, res, engine, trigger_label, source_label):
        detected_diseases = [
            {"disease": str(d["disease"]), "confidence": round(float(d["confidence"]), 1)}
            for d in res.get("detections", [])
        ]
        diseased_only = [d for d in detected_diseases if d["disease"] != "Healthy"]
        if diseased_only:
            top = max(diseased_only, key=lambda x: x["confidence"])
            primary_disease = str(top["disease"])
        else:
            primary_disease = str(detected_diseases[0]["disease"]) if detected_diseases else "Healthy"

        recommendation = rec_engine.get_recommendation(primary_disease)
        if isinstance(engine, UAVAerialTileEngine):
            panel_title = "[1] UAV 4K Aerial Tiled Detector"
        else:
            panel_title = "[1] Option A 2-Stage (YOLO + Disease Cls)"

        combined_2_panel = render_2panel_report(
            vis_img,
            detected_diseases,
            recommendation,
            panel_title=panel_title,
            draw_panel_title=False,
        )

        with self.capture_lock:
            self.capture_seq += 1
            cap_id = self.capture_seq
        filename = f"cap_{cap_id:04d}_{uuid.uuid4().hex[:6]}.jpg"
        out_path = os.path.join(CAPTURE_DIR, filename)
        cv2.imwrite(out_path, combined_2_panel)

        item = sanitize_json({
            "capture_id": cap_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "trigger": trigger_label,
            "source": source_label or self.source_label or "Live Stream",
            "primary_disease": primary_disease,
            "detected_diseases": detected_diseases,
            "recommendation": recommendation,
            "report_image_url": f"/static/outputs/captures/{filename}",
            "filename": filename,
        })
        with self.capture_lock:
            self.captured_items.append(item)
        return item

    def _refresh_capture_telemetry(self):
        report = self.get_complete_capture_report()
        with self.capture_lock:
            cfg = dict(self.capture_cfg)
        with self.lock:
            self.telemetry["capture_config"] = cfg
            self.telemetry["capture_count"] = report["total_captures"]
            self.telemetry["capture_summary"] = {
                "total_captures": report["total_captures"],
                "infected_captures": report["infected_captures"],
                "healthy_captures": report["healthy_captures"],
                "unique_disease_count": report["unique_disease_count"],
                "disease_breakdown": report["disease_breakdown"],
            }
            self.telemetry["latest_captures"] = list(reversed(report["captures"]))[:30]

    def capture_now(self, trigger="Manual"):
        with self.lock:
            bundle = self.latest_frame_bundle
            src_label = self.source_label
        if bundle is None:
            raise RuntimeError("No active video or webcam frame available to capture yet.")
        vis_img, res, engine = bundle
        item = self._save_capture(vis_img, res, engine, trigger, src_label)
        self._refresh_capture_telemetry()
        return item

    def clear_captures(self):
        with self.capture_lock:
            old_items = list(self.captured_items)
            self.captured_items.clear()
            self.capture_seq = 0
        for item in old_items:
            fname = item.get("filename")
            if fname:
                fpath = os.path.join(CAPTURE_DIR, fname)
                if os.path.exists(fpath):
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass
        self._refresh_capture_telemetry()

    def get_complete_capture_report(self):
        with self.capture_lock:
            captures = [dict(c) for c in self.captured_items]
            source = self.capture_session_source or self.source_label or "Webcam / Live Stream"

        total = len(captures)
        infected = sum(1 for c in captures if c["primary_disease"] != "Healthy")
        healthy = total - infected

        agg = {}
        for c in captures:
            seen_in_cap = set()
            for d in c.get("detected_diseases", []):
                name = str(d["disease"])
                conf = float(d["confidence"])
                if name == "Healthy":
                    continue
                entry = agg.setdefault(name, {"capture_ids": set(), "max_conf": 0.0})
                entry["capture_ids"].add(c["capture_id"])
                if conf > entry["max_conf"]:
                    entry["max_conf"] = conf
                seen_in_cap.add(name)
            if not seen_in_cap and c["primary_disease"] != "Healthy":
                name = c["primary_disease"]
                entry = agg.setdefault(name, {"capture_ids": set(), "max_conf": 0.0})
                entry["capture_ids"].add(c["capture_id"])

        breakdown = []
        for disease_name, info in sorted(agg.items(), key=lambda kv: (-len(kv[1]["capture_ids"]), -kv[1]["max_conf"])):
            rec = rec_engine.get_recommendation(disease_name)
            breakdown.append({
                "disease": disease_name,
                "capture_count": len(info["capture_ids"]),
                "max_confidence": round(info["max_conf"], 1),
                "recommendation": rec,
            })

        return sanitize_json({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": source,
            "total_captures": total,
            "infected_captures": infected,
            "healthy_captures": healthy,
            "unique_disease_count": len(breakdown),
            "disease_breakdown": breakdown,
            "captures": captures,
        })

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.stop()
            self.cap = None
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=1.5)
        self.worker = None
        with self.lock:
            self.telemetry["running"] = False

    def get_frame_bytes(self):
        with self.lock:
            return self.latest_jpeg

    def get_telemetry(self):
        with self.lock:
            return dict(self.telemetry)


drone_service = DroneStreamService()


def process_single_image(img_bgr, slot_id, mode="auto"):
    if len(img_bgr.shape) == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    engine = select_engine_for_frame(img_bgr, mode=mode)
    detected_diseases = []
    latency_ms = None
    engine_mode_name = "baseline_yolov8n"

    if engine is not None:
        out = engine.infer_frame(img_bgr, use_tracker=False)
        annotated_img = engine.annotate_frame(img_bgr, out)
        latency_ms = out["timings_ms"]["total"]
        for d in out["detections"]:
            detected_diseases.append({"disease": d["disease"], "confidence": d["confidence"]})
        if isinstance(engine, UAVAerialTileEngine):
            engine_mode_name = "uav_4k_tiled"
            panel_title = "[1] UAV 4K Aerial Tiled Detector"
        else:
            engine_mode_name = "option_a_2stage"
            panel_title = "[1] Option A 2-Stage (YOLO + Disease Cls)"
    else:
        results = baseline_model.predict(img_bgr, conf=0.15, verbose=False)
        boxes = results[0].boxes
        annotated_img = results[0].plot(line_width=2, font_size=1.0)
        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else 0
                cls_name = str(results[0].names[cls_id])
                conf = float(box.conf[0].item())
                detected_diseases.append({"disease": cls_name, "confidence": round(conf * 100, 1)})
        panel_title = "[1] YOLOv8 Disease Bounding Boxes"

    # Prioritize diseased prediction over Healthy when picking primary recommendation
    diseased_only = [d for d in detected_diseases if d["disease"] != "Healthy"]
    if diseased_only:
        top = max(diseased_only, key=lambda x: x["confidence"])
        primary_disease = str(top["disease"])
    else:
        primary_disease = str(detected_diseases[0]["disease"]) if detected_diseases else "Healthy"

    recommendation = rec_engine.get_recommendation(primary_disease)

    combined_2_panel = render_2panel_report(
        annotated_img,
        detected_diseases,
        recommendation,
        panel_title=panel_title,
        draw_panel_title=(engine is None),
    )
    timestamp = int(time.time() * 1000)
    out_filename = f"bbox_slot_{slot_id}_{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(os.path.join(STATIC_OUTPUT_DIR, out_filename), combined_2_panel)

    return sanitize_json({
        "slot_id": int(slot_id),
        "detected_diseases": detected_diseases,
        "disease_count": len(detected_diseases),
        "primary_disease": primary_disease,
        "recommendation": recommendation,
        "latency_ms": latency_ms,
        "engine_mode": engine_mode_name,
        "output_image_url": f"/static/outputs/{out_filename}?t={timestamp}",
    })


@app.route("/")
def index():
    uav = get_uav_engine()
    opt_a = get_option_a_engine()
    if uav is not None and opt_a is not None:
        lbl = "UAV 4K Aerial + Option A 2-Stage Ready"
    elif uav is not None:
        lbl = "UAV 4K Aerial Canopy Engine Ready"
    elif opt_a is not None:
        lbl = "Option A 2-Stage (YOLO + Disease Cls)"
    else:
        lbl = "YOLOv8 Baseline (outputs/best.pt)"
    return render_template("index.html", engine_label=lbl)


@app.route("/api/get_demo_images")
def get_demo_images():
    val_dir = os.path.join(BASE_DIR, "dataset", "valid", "images")
    img_files = glob.glob(os.path.join(val_dir, "*.jpg")) + glob.glob(os.path.join(val_dir, "*.png"))
    demo_urls = []
    timestamp = int(time.time() * 1000)
    for idx, img_p in enumerate(img_files[:5]):
        fname = f"demo_{idx+1}_{os.path.basename(img_p)}"
        dst = os.path.join(STATIC_OUTPUT_DIR, fname)
        if not os.path.exists(dst):
            img = cv2.imread(img_p)
            if img is not None:
                cv2.imwrite(dst, img)
        demo_urls.append(f"/static/outputs/{fname}?t={timestamp}")
    return jsonify({"status": "success", "images": demo_urls})


@app.route("/api/predict_slots", methods=["POST"])
def predict_slots():
    try:
        mode = str(request.form.get("mode", "auto")).strip() or "auto"
        results_list = []
        val_dir = os.path.join(BASE_DIR, "dataset", "valid", "images")
        demo_imgs = glob.glob(os.path.join(val_dir, "*.jpg")) + glob.glob(os.path.join(val_dir, "*.png"))

        uploaded_found = False
        for i in range(1, 6):
            file_key = f"slot_{i}"
            if file_key in request.files and request.files[file_key].filename != "":
                uploaded_found = True
                in_bytes = np.frombuffer(request.files[file_key].read(), np.uint8)
                img_bgr = cv2.imdecode(in_bytes, cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    results_list.append(process_single_image(img_bgr, i, mode=mode))

        if not uploaded_found and demo_imgs:
            for i in range(1, min(6, len(demo_imgs) + 1)):
                img_bgr = cv2.imread(demo_imgs[i - 1])
                if img_bgr is not None:
                    results_list.append(process_single_image(img_bgr, i, mode=mode))

        return jsonify({"status": "success", "results": sanitize_json(results_list)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/upload_video", methods=["POST"])
def drone_upload_video():
    try:
        if "video" not in request.files or request.files["video"].filename == "":
            return jsonify({"status": "error", "message": "No video file provided."}), 400

        mode = str(request.form.get("mode", "auto")).strip() or "auto"
        file_obj = request.files["video"]
        orig_name = secure_filename(file_obj.filename) or "uploaded_video.mp4"
        ext = os.path.splitext(orig_name)[1].lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            return jsonify({
                "status": "error",
                "message": f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
            }), 400

        save_name = f"vid_{uuid.uuid4().hex[:8]}_{orig_name}"
        save_path = os.path.join(STATIC_UPLOAD_DIR, save_name)
        file_obj.save(save_path)

        cap_check = cv2.VideoCapture(save_path)
        opened = cap_check.isOpened()
        frame_count = int(cap_check.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap_check.release()
        if not opened:
            os.remove(save_path)
            return jsonify({"status": "error", "message": "Uploaded file could not be decoded as a video."}), 400

        drone_service.start(
            save_path,
            display_name=f"Uploaded: {orig_name}",
            loop_override=False,
            save_annotated=True,
            mode=mode,
        )
        return jsonify({
            "status": "success",
            "filename": orig_name,
            "total_frames": frame_count,
            "message": f"Processing uploaded video '{orig_name}'",
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/replay", methods=["POST"])
def drone_replay():
    try:
        if not drone_service.last_source_args:
            return jsonify({"status": "error", "message": "No previous video session to replay."}), 400
        src, disp, loop_ov, save_ann, mode = drone_service.last_source_args
        drone_service.start(src, display_name=disp, loop_override=loop_ov, save_annotated=save_ann, mode=mode)
        return jsonify({"status": "success", "message": "Replaying video detection"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/start", methods=["POST"])
def drone_start():
    try:
        payload = request.get_json(silent=True) or {}
        source = str(payload.get("source", "demo")).strip()
        mode = str(payload.get("mode", "auto")).strip() or "auto"
        cap_cfg = payload.get("capture_config")
        if isinstance(cap_cfg, dict):
            drone_service.configure_capture(
                interval_enabled=cap_cfg.get("interval_enabled"),
                interval_sec=cap_cfg.get("interval_sec"),
                on_disease_enabled=cap_cfg.get("on_disease_enabled"),
                disease_cooldown_sec=cap_cfg.get("disease_cooldown_sec"),
            )
        if not source:
            return jsonify({"status": "error", "message": "Please enter a valid RTSP/UDP URL, camera index (0), or video file path."}), 400
        if source != "demo" and not source.isdigit() and not source.startswith(("rtsp://", "http://", "https://", "udp://")) and not os.path.exists(source):
            return jsonify({"status": "error", "message": f"Video source not found: '{source}'. Try dragging & dropping a video file instead."}), 400
        try:
            drone_service.start(source, mode=mode)
        except RuntimeError as rt_err:
            return jsonify({"status": "error", "message": str(rt_err)}), 400
        return jsonify({"status": "success", "message": f"Drone stream started ({source})"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/stop", methods=["POST"])
def drone_stop():
    drone_service.stop()
    return jsonify({"status": "success", "message": "Drone stream stopped"})


@app.route("/api/drone/telemetry")
def drone_telemetry():
    return jsonify({"status": "success", "telemetry": drone_service.get_telemetry()})


@app.route("/api/drone/capture/config", methods=["POST"])
def drone_capture_config():
    try:
        payload = request.get_json(silent=True) or {}
        cfg = drone_service.configure_capture(
            interval_enabled=payload.get("interval_enabled"),
            interval_sec=payload.get("interval_sec"),
            on_disease_enabled=payload.get("on_disease_enabled"),
            disease_cooldown_sec=payload.get("disease_cooldown_sec"),
        )
        return jsonify({"status": "success", "capture_config": cfg})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/capture/snapshot", methods=["POST"])
def drone_capture_snapshot():
    try:
        payload = request.get_json(silent=True) or {}
        trigger = str(payload.get("trigger", "Manual")).strip() or "Manual"
        try:
            item = drone_service.capture_now(trigger=trigger)
        except RuntimeError as rt_err:
            return jsonify({"status": "error", "message": str(rt_err)}), 400
        return jsonify({"status": "success", "capture": item, "report": drone_service.get_complete_capture_report()})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/capture/clear", methods=["POST"])
def drone_capture_clear():
    try:
        drone_service.clear_captures()
        return jsonify({"status": "success", "message": "Captured session report cleared"})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/capture/report")
def drone_capture_report():
    try:
        fmt = str(request.args.get("format", "json")).strip().lower()
        report = drone_service.get_complete_capture_report()
        if fmt == "csv":
            csv_text = render_capture_csv_report(report)
            return Response(
                csv_text,
                mimetype="text/csv; charset=utf-8",
                headers={"Content-Disposition": "attachment; filename=soybean_capture_report.csv"},
            )
        if fmt == "html":
            html_doc = render_capture_html_report(report)
            download = str(request.args.get("download", "0")).strip().lower() in ("1", "true", "yes")
            headers = {}
            if download:
                headers["Content-Disposition"] = "attachment; filename=soybean_capture_report.html"
            return Response(html_doc, mimetype="text/html; charset=utf-8", headers=headers)
        return jsonify({"status": "success", "report": report})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/drone/video_feed")
def drone_video_feed():
    def generate():
        last_sent = None
        # Emit an immediate placeholder frame while the first video frame is decoded/inferred
        if drone_service.get_frame_bytes() is None:
            placeholder = np.zeros((360, 640, 3), dtype=np.uint8) + 15
            cv2.putText(placeholder, "Initializing Option A Drone AI Feed...", (90, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (16, 185, 129), 2)
            ok_p, jpg_p = cv2.imencode(".jpg", placeholder)
            if ok_p:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg_p.tobytes() + b"\r\n"
                )
        while drone_service.running or drone_service.get_frame_bytes() is not None:
            frame_bytes = drone_service.get_frame_bytes()
            if frame_bytes is not None and frame_bytes is not last_sent:
                last_sent = frame_bytes
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            if not drone_service.running and frame_bytes is last_sent:
                break
            time.sleep(0.03)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.errorhandler(500)
def server_error(e):
    return jsonify({"status": "error", "message": f"Server error: {str(e)}"}), 500


@app.errorhandler(404)
def not_found(e):
    return jsonify({"status": "error", "message": "Endpoint not found"}), 404


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")


if __name__ == "__main__":
    print("🚀 Starting Web Server on http://127.0.0.1:5000")
    Timer(1.5, open_browser).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
