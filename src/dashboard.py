"""Module 9: Dashboard & Visualization (Matplotlib Analytics + Flask Web Dashboard)."""

import base64
from pathlib import Path
from typing import Any, Dict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template_string, request

from .pipeline import SurveillancePipeline


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def save_image_dashboard(
    analysis: Dict[str, Any],
    output_path: Path | str = "outputs/dashboard_summary.png",
) -> Path:
    """Create a 3x3 visual dashboard covering all 9 syllabus modules."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    proc = analysis["image_processing"]
    seg = analysis["segmentation"]
    feat = analysis["feature_extraction"]
    face = analysis["face_detection"]
    obj = analysis["object_detection"]
    ocr = analysis["ocr"]
    motion = analysis.get("motion")

    fig, axes = plt.subplots(3, 3, figsize=(16, 12), facecolor="#0f172a")
    fig.suptitle(
        "AI-Powered Smart Surveillance & Object Detection Dashboard",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    panels = [
        ("1. Resized Input Frame", proc.resized, None),
        ("1b. CLAHE Enhanced Gray", proc.clahe_enhanced, "gray"),
        ("2. Canny & Segmented Objects", seg.segmented_overlay, None),
        ("3. HOG Gradient Descriptors", feat.hog_visualization, None),
        (
            f"4. Haar Face Detection ({face.face_count})",
            face.annotated_image,
            None,
        ),
        (
            f"5. Object Detection ({obj.backend})",
            obj.annotated_image,
            None,
        ),
        (
            "6. Motion / Optical Flow",
            motion.flow_visualization if motion is not None else seg.sobel_edges,
            None if motion is not None else "inferno",
        ),
        (
            f"8. OCR Regions ({ocr.backend})",
            ocr.annotated_image,
            None,
        ),
    ]

    for ax, (title, img, cmap) in zip(axes.flat[:8], panels):
        ax.set_facecolor("#1e293b")
        if cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(_bgr_to_rgb(img))
        ax.set_title(title, color="#e2e8f0", fontsize=10, pad=6)
        ax.axis("off")

    # 9th panel: Object class distribution & key metrics
    ax_chart = axes.flat[8]
    ax_chart.set_facecolor("#1e293b")
    counts = obj.class_counts or {"none": 0}
    labels = list(counts.keys())
    values = list(counts.values())
    bars = ax_chart.bar(labels, values, color="#38bdf8", edgecolor="#0284c7")
    ax_chart.bar_label(bars, color="#f8fafc", fontsize=9)
    ax_chart.set_title("9. Detected Object Counts & Metrics", color="#e2e8f0", fontsize=10)
    ax_chart.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax_chart.spines.values():
        spine.set_color("#475569")

    summary_text = (
        f"Segments: {seg.object_count} | ORB KPs: {feat.orb_keypoint_count} | "
        f"Faces: {face.face_count}\nOCR: {ocr.text[:48]}"
    )
    ax_chart.text(
        0.5,
        -0.22,
        summary_text,
        transform=ax_chart.transAxes,
        ha="center",
        va="top",
        color="#94a3b8",
        fontsize=8.5,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI Smart Surveillance Dashboard</title>
  <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; }
    header { padding: 18px 28px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
    h1 { margin: 0; font-size: 1.25rem; color: #38bdf8; }
    .controls { display: flex; gap: 10px; align-items: center; }
    button, input[type=file]::file-selector-button { background: #0284c7; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
    button:hover { background: #0369a1; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; padding: 18px 28px 0; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }
    .card .label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; }
    .card .value { font-size: 1.35rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; padding: 18px 28px 28px; }
    .panel { background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; }
    .panel h3 { margin: 0; padding: 10px 14px; font-size: 0.92rem; background: #0b1220; color: #cbd5e1; }
    .panel img { width: 100%; display: block; object-fit: contain; background: #020617; max-height: 280px; }
    .ocr-box { padding: 0 28px 24px; }
    pre { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; color: #a5f3fc; overflow-x: auto; }
  </style>
</head>
<body>
  <header>
    <h1>AI-Powered Smart Surveillance &amp; Object Detection Dashboard</h1>
    <form class="controls" method="post" action="/analyze" enctype="multipart/form-data">
      <input type="file" name="image" accept="image/*" required />
      <button type="submit">Analyze Uploaded Image</button>
      <a href="/"><button type="button">Load Demo Scene</button></a>
    </form>
  </header>

  <section class="metrics">
    <div class="card"><div class="label">Detected Objects</div><div class="value">{{ metrics.object_count }}</div></div>
    <div class="card"><div class="label">Haar Faces</div><div class="value">{{ metrics.face_count }}</div></div>
    <div class="card"><div class="label">Segmented Regions</div><div class="value">{{ metrics.segment_count }}</div></div>
    <div class="card"><div class="label">ORB Keypoints</div><div class="value">{{ metrics.orb_keypoints }}</div></div>
    <div class="card"><div class="label">Detector Backend</div><div class="value" style="font-size:1rem;">{{ metrics.detector_backend }}</div></div>
  </section>

  <section class="grid">
    {% for title, b64 in panels %}
    <div class="panel">
      <h3>{{ title }}</h3>
      <img src="data:image/png;base64,{{ b64 }}" alt="{{ title }}" />
    </div>
    {% endfor %}
  </section>

  <section class="ocr-box">
    <h3>OCR Extracted Text ({{ metrics.ocr_backend }})</h3>
    <pre>{{ metrics.ocr_text }}</pre>
  </section>
</body>
</html>
"""


def create_dashboard_app(default_image_path: Path | str) -> Flask:
    """Create the Flask web dashboard application."""
    app = Flask(__name__)
    pipeline = SurveillancePipeline()

    def _render_for_image(bgr_img: np.ndarray) -> str:
        res = pipeline.analyze_image(bgr_img)
        proc = res["image_processing"]
        seg = res["segmentation"]
        feat = res["feature_extraction"]
        face = res["face_detection"]
        obj = res["object_detection"]
        ocr = res["ocr"]

        panels = [
            ("1. Original Resized Frame", _encode_png_b64(proc.resized)),
            ("1b. CLAHE Contrast Enhanced", _encode_png_b64(proc.clahe_enhanced)),
            ("2. Canny Edge Map", _encode_png_b64(seg.canny_edges)),
            ("2b. Contour Segmentation", _encode_png_b64(seg.segmented_overlay)),
            ("3. HOG Orientation Map", _encode_png_b64(feat.hog_visualization)),
            ("3b. ORB Keypoints", _encode_png_b64(feat.orb_keypoint_image)),
            ("4. Haar Cascade Face Detection", _encode_png_b64(face.annotated_image)),
            ("5. Object Detection (YOLO / Fallback)", _encode_png_b64(obj.annotated_image)),
            ("8. OCR Text Localization", _encode_png_b64(ocr.annotated_image)),
        ]
        metrics = {
            "object_count": len(obj.detections),
            "face_count": face.face_count,
            "segment_count": seg.object_count,
            "orb_keypoints": feat.orb_keypoint_count,
            "detector_backend": obj.backend,
            "ocr_backend": ocr.backend,
            "ocr_text": ocr.text or "(No readable text detected)",
        }
        return render_template_string(DASHBOARD_HTML, panels=panels, metrics=metrics)

    @app.route("/", methods=["GET"])
    def index():
        img = cv2.imread(str(default_image_path))
        if img is None:
            return "Default sample image missing.", 500
        return _render_for_image(img)

    @app.route("/analyze", methods=["POST"])
    def analyze():
        uploaded = request.files.get("image")
        if not uploaded:
            return "No image uploaded", 400
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return "Invalid image format", 400
        return _render_for_image(img)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "detector_backend": pipeline.object_detector.backend})

    return app


def launch_web_dashboard(
    default_image_path: Path | str, host: str = "127.0.0.1", port: int = 5000
) -> None:
    """Start the Flask surveillance analytics dashboard server."""
    app = create_dashboard_app(default_image_path)
    print(f"Surveillance Web Dashboard running at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
