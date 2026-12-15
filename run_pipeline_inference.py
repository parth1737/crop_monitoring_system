"""
run_pipeline_inference.py
==========================
End-to-End Soybean Disease Detection & Pesticide Recommendation Pipeline.
Processes input crop imagery, detects diseases (YOLOv8-nano), queries pesticide
recommendation engine, and exports 2-panel visualization cards.
"""

import os
import glob
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE_DIR, ".yolo_cfg"))
os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)

from ultralytics import YOLO

from recommendation_engine import PesticideRecommendationEngine
from report_utils import render_2panel_report


def process_test_pipeline(num_images=5):
    model_path = os.path.join(BASE_DIR, "outputs", "best.pt")
    valid_img_dir = os.path.join(BASE_DIR, "dataset", "valid", "images")
    output_pred_dir = os.path.join(BASE_DIR, "outputs", "predictions")
    os.makedirs(output_pred_dir, exist_ok=True)

    print("=" * 70)
    print("🌾 RUNNING SOYBEAN DISEASE DETECTION PIPELINE (2-PANEL LAYOUT)")
    print("=" * 70)

    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return

    print(f"📦 Loading trained YOLOv8 model: {model_path}")
    model = YOLO(model_path)
    rec_engine = PesticideRecommendationEngine()

    img_files = glob.glob(os.path.join(valid_img_dir, "*.jpg")) + glob.glob(os.path.join(valid_img_dir, "*.png"))
    if not img_files:
        print("❌ No test images found in validation directory.")
        return

    img_files = img_files[:num_images]
    print(f"📸 Found {len(img_files)} test images. Processing...\n")

    for idx, img_path in enumerate(img_files):
        filename = os.path.basename(img_path)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue

        results = model.predict(img_path, conf=0.20, verbose=False)
        boxes = results[0].boxes

        detected_diseases = []
        annotated_img = results[0].plot(line_width=2, font_size=1.0)

        if len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else 0
                cls_name = str(results[0].names[cls_id])
                conf = float(box.conf[0].item())
                detected_diseases.append({"disease": cls_name, "confidence": round(conf * 100, 1)})

        primary_disease = detected_diseases[0]["disease"] if detected_diseases else "Healthy"
        recommendation = rec_engine.get_recommendation(primary_disease)

        combined_2_panel = render_2panel_report(
            annotated_img,
            detected_diseases,
            recommendation,
            panel_title="[1] YOLOv8 Disease Bounding Boxes",
            draw_panel_title=True,
        )

        out_path = os.path.join(output_pred_dir, f"pipeline_output_{idx+1}_{filename}")
        cv2.imwrite(out_path, combined_2_panel)

        print(f"[{idx+1}/{len(img_files)}] Processed: {filename}")
        print(f"   • Detected Diseases : {[d['disease'] for d in detected_diseases] if detected_diseases else 'Healthy'}")
        print(f"   • Recommendation    : {recommendation.get('recommended_pesticide')}")
        print(f"   • Saved 2-Panel Output : {out_path}\n")

    print(f"🎉 2-Panel Pipeline Execution Finished! Saved to: {output_pred_dir}\n")


if __name__ == "__main__":
    process_test_pipeline()
