"""Module 6: Motion Detection (Background Subtraction MOG2 + Farneback Optical Flow)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MotionResult:
    """Outputs from background subtraction and dense optical flow."""

    fg_mask: np.ndarray
    motion_overlay: np.ndarray
    flow_visualization: np.ndarray
    motion_boxes: List[Tuple[int, int, int, int]]
    motion_percentage: float
    mean_flow_magnitude: float
    motion_alert: bool


class MotionDetector:
    """Detects scene motion via MOG2 background subtraction and Farneback optical flow."""

    def __init__(
        self,
        history: int = 200,
        var_threshold: float = 32.0,
        min_motion_area: int = 450,
        alert_threshold_pct: float = 1.5,
    ) -> None:
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )
        self.min_motion_area = min_motion_area
        self.alert_threshold_pct = alert_threshold_pct
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset optical flow state between independent video clips."""
        self._prev_gray = None

    def detect(self, frame: np.ndarray) -> MotionResult:
        """Compute foreground motion mask, motion bounding boxes, and optical flow."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Background subtraction (MOG2)
        raw_mask = self.bg_subtractor.apply(blurred)
        _, fg_mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion_overlay = frame.copy()
        motion_boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_motion_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            motion_boxes.append((x, y, x + w, y + h))
            cv2.rectangle(motion_overlay, (x, y), (x + w, y + h), (0, 80, 255), 2)
            cv2.putText(
                motion_overlay,
                "MOTION",
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 80, 255),
                2,
                cv2.LINE_AA,
            )

        motion_pct = 100.0 * float(np.count_nonzero(fg_mask)) / float(fg_mask.size)

        # 2. Dense Optical Flow (Farneback)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            flow_vis = np.zeros_like(frame)
            mean_mag = 0.0
        else:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mean_mag = float(np.mean(mag))

            hsv = np.zeros_like(frame)
            hsv[..., 1] = 255
            hsv[..., 0] = ang * 180 / np.pi / 2
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            flow_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        self._prev_gray = gray
        motion_alert = motion_pct >= self.alert_threshold_pct or len(motion_boxes) > 0

        return MotionResult(
            fg_mask=fg_mask,
            motion_overlay=motion_overlay,
            flow_visualization=flow_vis,
            motion_boxes=motion_boxes,
            motion_percentage=motion_pct,
            mean_flow_magnitude=mean_mag,
            motion_alert=motion_alert,
        )
