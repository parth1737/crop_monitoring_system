"""
report_utils.py
===============
Shared 2-panel diagnostic visualization renderer used by app.py and run_pipeline_inference.py.
"""

import cv2
import numpy as np


def render_2panel_report(
    annotated_img,
    detected_diseases,
    recommendation,
    panel_title="[1] YOLOv8 Disease Bounding Boxes",
    draw_panel_title=True,
):
    """Combines left annotated detection image with right Soybean Disease Report card."""
    card_h, card_w = 540, 420
    card_panel = np.zeros((card_h, card_w, 3), dtype=np.uint8) + 25

    cv2.putText(card_panel, "SOYBEAN DISEASE REPORT", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.line(card_panel, (15, 45), (405, 45), (100, 100, 100), 1)
    cv2.putText(card_panel, "DETECTED LEAF DISEASES:", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 2)

    y_pos = 100
    if detected_diseases:
        unique_diseases = {}
        for d in detected_diseases:
            d_name, d_conf = d["disease"], d["confidence"]
            if d_name not in unique_diseases or d_conf > unique_diseases[d_name]:
                unique_diseases[d_name] = d_conf
        for d_name, d_conf in unique_diseases.items():
            d_line = f"- {d_name} ({d_conf}%)"
            if len(d_line) > 36:
                d_line = d_line[:34] + ".."
            cv2.putText(card_panel, d_line, (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            y_pos += 22
    else:
        cv2.putText(card_panel, "- Healthy Crop Leaf", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
        y_pos += 22

    cv2.line(card_panel, (15, y_pos + 5), (405, y_pos + 5), (100, 100, 100), 1)
    y_pos += 30
    cv2.putText(card_panel, "RECOMMENDED TREATMENT:", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
    y_pos += 25

    rec_lines = [
        f"Product: {recommendation.get('recommended_pesticide')}",
        f"Active: {recommendation.get('active_ingredient')}",
        f"Dosage: {recommendation.get('dosage_per_ha')} / ha",
        f"Water Vol: {recommendation.get('water_volume_per_ha')} / ha",
        f"Interval: {recommendation.get('spray_interval_days')} days",
        f"Safety Buffer: {recommendation.get('safety_buffer_m')} meters",
    ]
    for line in rec_lines:
        cv2.putText(card_panel, str(line), (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
        y_pos += 22

    cv2.line(card_panel, (15, y_pos + 5), (405, y_pos + 5), (100, 100, 100), 1)
    y_pos += 25
    cv2.putText(card_panel, "Application Notes:", (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    y_pos += 20

    curr_line = ""
    for w_word in str(recommendation.get("application_notes", "")).split():
        if len(curr_line + " " + w_word) < 36:
            curr_line += " " + w_word
        else:
            cv2.putText(card_panel, curr_line.strip(), (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
            y_pos += 18
            curr_line = w_word
    if curr_line and y_pos < card_h - 10:
        cv2.putText(card_panel, curr_line.strip(), (15, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    p1 = cv2.resize(annotated_img, (640, card_h))
    if draw_panel_title and panel_title:
        cv2.putText(p1, panel_title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return np.hstack([p1, card_panel])
