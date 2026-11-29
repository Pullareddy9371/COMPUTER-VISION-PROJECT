"""Module 2: Image Segmentation (edge detection, thresholding, contour segmentation)."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Outputs from edge detection, thresholding, and contour segmentation."""

    sobel_edges: np.ndarray
    canny_edges: np.ndarray
    otsu_mask: np.ndarray
    adaptive_mask: np.ndarray
    morph_mask: np.ndarray
    segmented_overlay: np.ndarray
    bounding_boxes: List[Tuple[int, int, int, int]]
    object_count: int


class ImageSegmenter:
    """Performs classical edge detection, thresholding, and contour segmentation."""

    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        min_contour_area: int = 400,
    ) -> None:
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_contour_area = min_contour_area

    @staticmethod
    def sobel_edges(gray: np.ndarray) -> np.ndarray:
        """Compute gradient magnitude via Sobel X and Y operators."""
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        return np.clip(magnitude, 0, 255).astype(np.uint8)

    def canny_edges(self, gray: np.ndarray) -> np.ndarray:
        """Detect crisp multi-stage edges using the Canny edge detector."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        return cv2.Canny(blurred, self.canny_low, self.canny_high)

    @staticmethod
    def threshold_masks(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Otsu global threshold and Gaussian adaptive threshold masks."""
        _, otsu = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            4,
        )
        return otsu, adaptive

    @staticmethod
    def refine_mask(mask: np.ndarray) -> np.ndarray:
        """Clean small noise and bridge small gaps with morphological closing/opening."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        return opened

    def segment(self, bgr_image: np.ndarray, gray: np.ndarray | None = None) -> SegmentationResult:
        """Run edge detection, thresholding, and contour-based object segmentation."""
        if gray is None:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

        sobel = self.sobel_edges(gray)
        canny = self.canny_edges(gray)
        otsu, adaptive = self.threshold_masks(gray)
        # Combine Canny edge support with refined foreground mask for crisp object contours
        edge_dilated = cv2.dilate(
            canny, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1
        )
        morph = self.refine_mask(cv2.bitwise_or(edge_dilated, otsu))

        contours, _ = cv2.findContours(
            morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        overlay = bgr_image.copy()
        boxes: List[Tuple[int, int, int, int]] = []
        max_area = 0.55 * float(gray.shape[0] * gray.shape[1])
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < self.min_contour_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x, y, w, h))
            color = (0, 220, 120) if idx % 2 == 0 else (255, 165, 0)
            cv2.drawContours(overlay, [contour], -1, color, 2)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(
                overlay,
                f"Seg#{len(boxes)} ({int(area)}px)",
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return SegmentationResult(
            sobel_edges=sobel,
            canny_edges=canny,
            otsu_mask=otsu,
            adaptive_mask=adaptive,
            morph_mask=morph,
            segmented_overlay=overlay,
            bounding_boxes=boxes,
            object_count=len(boxes),
        )
