"""
report_utils.py
===============
Shared 2-panel diagnostic visualization renderer used by app.py and run_pipeline_inference.py.
"""

import csv
import html
import io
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


def render_capture_csv_report(report):
    """Formats a capture session report dict into CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Capture ID",
        "Timestamp",
        "Trigger",
        "Source",
        "Primary Disease",
        "All Detected Diseases",
        "Recommended Pesticide",
        "Active Ingredient",
        "Dosage / ha",
        "Water Volume / ha",
        "Spray Interval (days)",
        "Safety Buffer (m)",
        "Report Image URL",
    ])
    for item in report.get("captures", []):
        rec = item.get("recommendation", {})
        det_str = "; ".join(f"{d['disease']} ({d['confidence']}%)" for d in item.get("detected_diseases", []))
        writer.writerow([
            item.get("capture_id"),
            item.get("timestamp"),
            item.get("trigger"),
            item.get("source"),
            item.get("primary_disease"),
            det_str or "Healthy (100%)",
            rec.get("recommended_pesticide", ""),
            rec.get("active_ingredient", ""),
            rec.get("dosage_per_ha", ""),
            rec.get("water_volume_per_ha", ""),
            rec.get("spray_interval_days", ""),
            rec.get("safety_buffer_m", ""),
            item.get("report_image_url", ""),
        ])
    return buf.getvalue()


def render_capture_html_report(report):
    """Generates a standalone printable HTML summary report for a webcam/drone capture session."""
    esc = html.escape
    summary_rows = ""
    for row in report.get("disease_breakdown", []):
        rec = row.get("recommendation", {})
        summary_rows += (
            f"<tr>"
            f"<td><strong>{esc(str(row['disease']))}</strong></td>"
            f"<td>{row['capture_count']}</td>"
            f"<td>{row['max_confidence']}%</td>"
            f"<td>{esc(str(rec.get('recommended_pesticide', 'N/A')))}</td>"
            f"<td>{esc(str(rec.get('active_ingredient', 'N/A')))}</td>"
            f"<td>{esc(str(rec.get('dosage_per_ha', 'N/A')))} / ha</td>"
            f"<td>{esc(str(rec.get('water_volume_per_ha', 'N/A')))} / ha</td>"
            f"<td>{esc(str(rec.get('spray_interval_days', 'N/A')))} days</td>"
            f"<td>{esc(str(rec.get('safety_buffer_m', 'N/A')))} m</td>"
            f"</tr>"
        )
    if not summary_rows:
        summary_rows = '<tr><td colspan="9">No disease captures recorded yet.</td></tr>'

    capture_cards = ""
    for item in report.get("captures", []):
        rec = item.get("recommendation", {})
        capture_cards += (
            f"<div class='card'>"
            f"<div class='meta'><strong>Capture #{item['capture_id']}</strong> | "
            f"{esc(str(item['timestamp']))} | Trigger: <em>{esc(str(item['trigger']))}</em> | "
            f"Primary: <strong>{esc(str(item['primary_disease']))}</strong></div>"
            f"<div class='rx'>Treatment: {esc(str(rec.get('recommended_pesticide', 'N/A')))} "
            f"({esc(str(rec.get('dosage_per_ha', 'N/A')))} / ha) — {esc(str(rec.get('application_notes', '')))}</div>"
            f"<img src='{esc(str(item.get('report_image_url', '')))}' alt='Capture {item['capture_id']}'>"
            f"</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Soybean Webcam &amp; Drone Capture Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 24px; color: #111827; background: #f8fafc; }}
  h1, h2 {{ color: #065f46; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #047857; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; margin-bottom: 24px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #ecfdf5; color: #064e3b; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; margin-bottom: 16px; page-break-inside: avoid; }}
  .meta {{ font-size: 14px; margin-bottom: 6px; }}
  .rx {{ font-size: 13px; color: #065f46; margin-bottom: 10px; }}
  img {{ max-width: 100%; border-radius: 6px; border: 1px solid #e2e8f0; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <div class="no-print" style="margin-bottom: 14px;">
    <button onclick="window.print()" style="padding:8px 16px;background:#059669;color:#fff;border:none;border-radius:6px;cursor:pointer;">Print / Save as PDF</button>
  </div>
  <h1>Soybean Crop Health &amp; Disease Capture Report</h1>
  <p>Generated: {esc(str(report.get('generated_at', '')))} | Source: {esc(str(report.get('source', 'Live Camera / Stream')))}</p>
  <div class="kpis">
    <div class="kpi"><div>Total Captures</div><div class="val">{report.get('total_captures', 0)}</div></div>
    <div class="kpi"><div>Infected Captures</div><div class="val">{report.get('infected_captures', 0)}</div></div>
    <div class="kpi"><div>Healthy Captures</div><div class="val">{report.get('healthy_captures', 0)}</div></div>
    <div class="kpi"><div>Unique Diseases</div><div class="val">{report.get('unique_disease_count', 0)}</div></div>
  </div>
  <h2>Consolidated Disease &amp; Pesticide Prescription Summary</h2>
  <table>
    <thead>
      <tr>
        <th>Disease Class</th><th>Captures</th><th>Max Conf</th><th>Pesticide</th>
        <th>Active Ingredient</th><th>Dosage</th><th>Water Vol</th><th>Interval</th><th>Buffer</th>
      </tr>
    </thead>
    <tbody>{summary_rows}</tbody>
  </table>
  <h2>Captured Diagnostic Snapshots ({report.get('total_captures', 0)})</h2>
  {capture_cards or '<p>No captures recorded in this session.</p>'}
</body>
</html>"""
