"""Module 4: Face Detection using Viola-Jones Haar Cascade Classifier."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    """Detected face and eye bounding boxes plus annotated image."""

    annotated_image: np.ndarray
    face_boxes: List[Tuple[int, int, int, int]]
    eye_boxes: List[Tuple[int, int, int, int]]
    face_count: int


class FaceDetector:
    """Detects human faces and eyes using OpenCV Haar Cascade classifiers."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 4,
        min_size: Tuple[int, int] = (24, 24),
        privacy_blur: bool = False,
    ) -> None:
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.privacy_blur = privacy_blur

        face_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        eye_xml = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"

        self.face_cascade = None
        self.eye_cascade = None
        self.backend = "haar-cascade"

        if hasattr(cv2, "CascadeClassifier") and face_xml.exists():
            fc = cv2.CascadeClassifier(str(face_xml))
            if not fc.empty():
                self.face_cascade = fc
            if eye_xml.exists():
                ec = cv2.CascadeClassifier(str(eye_xml))
                if not ec.empty():
                    self.eye_cascade = ec

        if self.face_cascade is None:
            self.backend = "skin-geometry-fallback"
            print(
                "[FaceDetector] Warning: OpenCV Haar Cascade unavailable in this cv2 build. "
                "Using skin/geometry fallback (install opencv-python<5 for Viola-Jones Haar)."
            )

    def detect(self, image: np.ndarray) -> FaceDetectionResult:
        """Detect faces (and eyes inside each face ROI) in a BGR image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size,
            )
        else:
            faces = self._detect_skin_regions(image)

        annotated = image.copy()
        face_boxes: List[Tuple[int, int, int, int]] = []
        eye_boxes: List[Tuple[int, int, int, int]] = []

        for idx, (x, y, w, h) in enumerate(faces, start=1):
            box = (int(x), int(y), int(w), int(h))
            face_boxes.append(box)

            if self.privacy_blur:
                roi = annotated[y : y + h, x : x + w]
                annotated[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (35, 35), 25)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 80, 80), 2)
            cv2.putText(
                annotated,
                f"Face #{idx}",
                (x, max(16, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 80, 80),
                2,
                cv2.LINE_AA,
            )

            if self.eye_cascade is not None:
                roi_gray = gray[y : y + h, x : x + w]
                eyes = self.eye_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10)
                )
                for ex, ey, ew, eh in eyes:
                    eye_box = (int(x + ex), int(y + ey), int(ew), int(eh))
                    eye_boxes.append(eye_box)
                    cv2.rectangle(
                        annotated,
                        (eye_box[0], eye_box[1]),
                        (eye_box[0] + ew, eye_box[1] + eh),
                        (0, 220, 255),
                        1,
                    )

        return FaceDetectionResult(
            annotated_image=annotated,
            face_boxes=face_boxes,
            eye_boxes=eye_boxes,
            face_count=len(face_boxes),
        )

    def _detect_skin_regions(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Fallback face-like region detector using YCrCb skin chrominance & aspect ratio."""
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(
            ycrcb, np.array([60, 133, 77], dtype=np.uint8), np.array([255, 173, 127], dtype=np.uint8)
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w >= self.min_size[0] and h >= self.min_size[1] and 0.65 <= w / float(max(h, 1)) <= 1.5:
                boxes.append((x, y, w, h))
        return boxes
