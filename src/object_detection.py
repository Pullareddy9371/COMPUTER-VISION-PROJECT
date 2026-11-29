"""Module 5: Multiple Object Detection and Classification using Ultralytics YOLO."""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO  # type: ignore

    ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False


@dataclass
class Detection:
    """Single object detection entry."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int = -1


@dataclass
class ObjectDetectionResult:
    """Aggregated detection output and annotated frame."""

    annotated_image: np.ndarray
    detections: List[Detection]
    class_counts: Dict[str, int]
    backend: str


class ObjectDetector:
    """
    Detects and classifies multiple objects using Ultralytics YOLO.
    Falls back cleanly to OpenCV HOG People Detector + contour classification
    when `ultralytics` or model weights are unavailable offline.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        classes: Optional[List[int]] = None,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.classes = classes
        self.model = None
        self.backend = "opencv-fallback"

        if ULTRALYTICS_AVAILABLE:
            try:
                self.model = YOLO(model_path)
                self.backend = f"ultralytics:{model_path}"
            except Exception as exc:
                print(
                    f"[ObjectDetector] Warning: Could not load YOLO weights ({exc}). "
                    "Using OpenCV HOG/contour fallback."
                )

        # Fallback pedestrian HOG detector (available on standard OpenCV 4.x)
        self._hog_people = None
        if hasattr(cv2, "HOGDescriptor") and hasattr(
            cv2, "HOGDescriptor_getDefaultPeopleDetector"
        ):
            self._hog_people = cv2.HOGDescriptor()
            self._hog_people.setSVMDetector(
                cv2.HOGDescriptor_getDefaultPeopleDetector()
            )

    def detect(self, image: np.ndarray) -> ObjectDetectionResult:
        """Run object detection on a BGR frame."""
        if self.model is not None:
            return self._detect_yolo(image)
        return self._detect_fallback(image)

    def _detect_yolo(self, image: np.ndarray) -> ObjectDetectionResult:
        """Run Ultralytics YOLO inference."""
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            classes=self.classes,
            verbose=False,
        )
        detections: List[Detection] = []
        annotated = image.copy()

        if results:
            result = results[0]
            names = result.names
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = str(names.get(cls_id, f"class_{cls_id}"))
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        class_id=cls_id,
                    )
                )

        annotated = self.draw_detections(annotated, detections)
        counts = dict(Counter(d.label for d in detections))
        return ObjectDetectionResult(
            annotated_image=annotated,
            detections=detections,
            class_counts=counts,
            backend=self.backend,
        )

    def _detect_fallback(self, image: np.ndarray) -> ObjectDetectionResult:
        """
        Lightweight OpenCV fallback detector (HOG people + aspect-ratio contour heuristic)
        used only when Ultralytics YOLO is not installed or offline weights are absent.
        """
        detections: List[Detection] = []

        # 1. OpenCV HOG pedestrian detection (if available in cv2 build)
        if self._hog_people is not None:
            rects, weights = self._hog_people.detectMultiScale(
                image, winStride=(8, 8), padding=(8, 8), scale=1.05
            )
            for (x, y, w, h), weight in zip(rects, weights):
                conf = float(min(0.99, max(0.35, float(weight))))
                if conf >= self.conf_threshold:
                    detections.append(
                        Detection(
                            label="person",
                            confidence=conf,
                            bbox=(int(x), int(y), int(x + w), int(y + h)),
                            class_id=0,
                        )
                    )

        # 2. Salient object contour heuristic for surveillance objects (vehicle/box)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        img_area = image.shape[0] * image.shape[1]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < max(1200, 0.005 * img_area) or area > 0.6 * img_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(h, 1))
            if aspect > 1.35:
                label = "vehicle"
                cls_id = 2
            elif aspect < 0.75:
                label = "person"
                cls_id = 0
            else:
                label = "object"
                cls_id = 99

            # Skip duplicate overlap with HOG detection
            cand_box = (x, y, x + w, y + h)
            if any(self._iou(cand_box, d.bbox) > 0.4 for d in detections):
                continue

            detections.append(
                Detection(
                    label=label,
                    confidence=0.62,
                    bbox=cand_box,
                    class_id=cls_id,
                )
            )

        annotated = self.draw_detections(image.copy(), detections)
        counts = dict(Counter(d.label for d in detections))
        return ObjectDetectionResult(
            annotated_image=annotated,
            detections=detections,
            class_counts=counts,
            backend=self.backend,
        )

    @staticmethod
    def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1, (bx2 - bx1) * (by2 - by1))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def draw_detections(image: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render labeled bounding boxes and confidence badges onto a BGR image."""
        palette = {
            "person": (0, 220, 100),
            "car": (255, 160, 0),
            "vehicle": (255, 160, 0),
            "truck": (255, 110, 40),
            "bus": (255, 200, 0),
            "bicycle": (180, 100, 255),
        }
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = palette.get(det.label.lower(), (0, 200, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            text = f"{det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                image,
                (x1, max(0, y1 - th - 8)),
                (x1 + tw + 6, y1),
                color,
                -1,
            )
            cv2.putText(
                image,
                text,
                (x1 + 3, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (15, 15, 15),
                1,
                cv2.LINE_AA,
            )
        return image
