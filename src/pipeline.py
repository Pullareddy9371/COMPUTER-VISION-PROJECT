"""Unified Surveillance Pipeline combining all 9 Computer Vision syllabus modules."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from .face_detection import FaceDetector
from .feature_extraction import FeatureExtractor
from .image_processing import ImageProcessor
from .motion_detection import MotionDetector
from .object_detection import ObjectDetector
from .object_tracking import CentroidTracker
from .ocr_integration import OCRProcessor
from .segmentation import ImageSegmenter


class SurveillancePipeline:
    """End-to-end Computer Vision pipeline integrating Modules 1 through 8."""

    def __init__(
        self,
        yolo_model: str = "yolov8n.pt",
        yolo_conf: float = 0.35,
        privacy_blur_faces: bool = False,
    ) -> None:
        self.processor = ImageProcessor()
        self.segmenter = ImageSegmenter()
        self.feature_extractor = FeatureExtractor()
        self.face_detector = FaceDetector(privacy_blur=privacy_blur_faces)
        self.object_detector = ObjectDetector(
            model_path=yolo_model, conf_threshold=yolo_conf
        )
        self.motion_detector = MotionDetector()
        self.tracker = CentroidTracker(max_disappeared=15, max_distance=90.0)
        self.ocr_processor = OCRProcessor()

    def analyze_image(self, image: np.ndarray) -> Dict[str, Any]:
        """Run image processing, segmentation, features, face, YOLO, and OCR."""
        proc_res = self.processor.process(image)
        seg_res = self.segmenter.segment(proc_res.resized, proc_res.clahe_enhanced)
        feat_res = self.feature_extractor.extract(proc_res.resized)
        face_res = self.face_detector.detect(proc_res.resized)
        obj_res = self.object_detector.detect(proc_res.resized)
        ocr_res = self.ocr_processor.extract_text(proc_res.resized)

        return {
            "image_processing": proc_res,
            "segmentation": seg_res,
            "feature_extraction": feat_res,
            "face_detection": face_res,
            "object_detection": obj_res,
            "ocr": ocr_res,
        }

    def process_video(
        self,
        source: Union[str, int, Path],
        output_video_path: Optional[Union[str, Path]] = "outputs/surveillance_output.mp4",
        report_json_path: Optional[Union[str, Path]] = "outputs/video_report.json",
        max_frames: Optional[int] = None,
        show_window: bool = False,
        ocr_interval: int = 15,
    ) -> Dict[str, Any]:
        """Process a video file or webcam stream with detection, motion, tracking, and OCR."""
        cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")

        self.motion_detector.reset()
        self.tracker = CentroidTracker(max_disappeared=15, max_distance=90.0)

        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        width, height = self.processor.target_size
        writer = None
        if output_video_path is not None:
            out_path = Path(output_video_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))

        frame_idx = 0
        total_faces = 0
        motion_alert_frames = 0
        max_active_tracks = 0
        last_ocr_text = ""
        class_totals: Dict[str, int] = {}
        key_frame_analysis: Optional[Dict[str, Any]] = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                proc_res = self.processor.process(frame)
                resized = proc_res.resized

                motion_res = self.motion_detector.detect(resized)
                obj_res = self.object_detector.detect(resized)
                face_res = self.face_detector.detect(resized)

                # Combine detections (or motion boxes if detector finds none) for tracking
                track_inputs = [(d.bbox, d.label) for d in obj_res.detections]
                if not track_inputs and motion_res.motion_boxes:
                    track_inputs = [(b, "moving_obj") for b in motion_res.motion_boxes]
                tracks = self.tracker.update(track_inputs)

                if frame_idx == 1 or frame_idx % ocr_interval == 0:
                    ocr_res = self.ocr_processor.extract_text(resized)
                    last_ocr_text = ocr_res.text

                total_faces += face_res.face_count
                if motion_res.motion_alert:
                    motion_alert_frames += 1
                max_active_tracks = max(max_active_tracks, len(tracks))
                for k, v in obj_res.class_counts.items():
                    class_totals[k] = class_totals.get(k, 0) + v

                # Compose surveillance HUD frame
                hud = self.tracker.draw_tracks(obj_res.annotated_image, tracks)
                for (fx, fy, fw, fh) in face_res.face_boxes:
                    cv2.rectangle(hud, (fx, fy), (fx + fw, fy + fh), (255, 90, 90), 2)

                status_bar = (
                    f"Frame:{frame_idx} | Tracks:{len(tracks)} | "
                    f"Motion:{motion_res.motion_percentage:.1f}% | "
                    f"Flow:{motion_res.mean_flow_magnitude:.2f}"
                )
                cv2.rectangle(hud, (0, 0), (width, 32), (15, 23, 42), -1)
                cv2.putText(
                    hud,
                    status_bar,
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (56, 189, 248),
                    1,
                    cv2.LINE_AA,
                )
                if motion_res.motion_alert:
                    cv2.putText(
                        hud,
                        "ALERT: MOTION",
                        (width - 155, 55),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 80, 255),
                        2,
                        cv2.LINE_AA,
                    )

                if writer is not None:
                    writer.write(hud)

                # Capture mid-video snapshot for dashboard summary
                if frame_idx == 15 or (frame_idx == 1 and key_frame_analysis is None):
                    key_frame_analysis = self.analyze_image(resized)
                    key_frame_analysis["motion"] = motion_res

                if show_window:
                    cv2.imshow("AI Smart Surveillance HUD (Press Q to quit)", hud)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                if max_frames is not None and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show_window:
                cv2.destroyAllWindows()

        summary = {
            "frames_processed": frame_idx,
            "detector_backend": self.object_detector.backend,
            "ocr_backend": self.ocr_processor.backend if hasattr(self.ocr_processor, "backend") else ("tesseract-ocr" if self.ocr_processor.is_tesseract_ready else "text-roi-fallback"),
            "motion_alert_frames": motion_alert_frames,
            "max_concurrent_tracks": max_active_tracks,
            "total_unique_track_ids": self.tracker.next_object_id - 1,
            "total_face_detections": total_faces,
            "cumulative_object_counts": class_totals,
            "last_ocr_text": last_ocr_text,
            "output_video": str(output_video_path) if output_video_path else None,
            "key_frame_analysis": key_frame_analysis,
        }

        if report_json_path is not None:
            r_path = Path(report_json_path)
            r_path.parent.mkdir(parents=True, exist_ok=True)
            serializable = {k: v for k, v in summary.items() if k != "key_frame_analysis"}
            r_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

        return summary
