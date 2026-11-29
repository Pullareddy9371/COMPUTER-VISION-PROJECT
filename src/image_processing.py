"""Module 1: Image Processing (loading, resizing, grayscale conversion, enhancement)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np


@dataclass
class ImageProcessingResult:
    """Container holding intermediate and final image processing outputs."""

    original: np.ndarray
    resized: np.ndarray
    grayscale: np.ndarray
    denoised: np.ndarray
    equalized: np.ndarray
    clahe_enhanced: np.ndarray
    sharpened: np.ndarray


class ImageProcessor:
    """Performs foundational image preprocessing and enhancement operations."""

    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 480),
        clahe_clip_limit: float = 2.5,
        clahe_grid_size: Tuple[int, int] = (8, 8),
    ) -> None:
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit, tileGridSize=clahe_grid_size
        )

    @staticmethod
    def load_image(image_path: Union[str, Path]) -> np.ndarray:
        """Load a BGR image from disk with validation."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Failed to decode image file: {path}")
        return image

    def resize_image(
        self, image: np.ndarray, size: Tuple[int, int] | None = None
    ) -> np.ndarray:
        """Resize image to target (width, height) using area/linear interpolation."""
        width, height = size or self.target_size
        interp = (
            cv2.INTER_AREA
            if image.shape[1] > width or image.shape[0] > height
            else cv2.INTER_LINEAR
        )
        return cv2.resize(image, (width, height), interpolation=interp)

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert BGR image to single-channel grayscale."""
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def denoise(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Apply Gaussian blur to suppress sensor noise while preserving structure."""
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        return cv2.GaussianBlur(image, (k, k), 0)

    def enhance_contrast(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply global histogram equalization and local CLAHE enhancement."""
        equalized = cv2.equalizeHist(gray)
        clahe_enhanced = self.clahe.apply(gray)
        return equalized, clahe_enhanced

    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """Enhance fine edges using an unsharp-style convolution kernel."""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(image, -1, kernel)

    def process(self, image: np.ndarray) -> ImageProcessingResult:
        """Run the full Module 1 preprocessing pipeline on a BGR image."""
        resized = self.resize_image(image)
        gray = self.to_grayscale(resized)
        denoised = self.denoise(gray)
        equalized, clahe_enhanced = self.enhance_contrast(denoised)
        sharpened = self.sharpen(clahe_enhanced)
        return ImageProcessingResult(
            original=image,
            resized=resized,
            grayscale=gray,
            denoised=denoised,
            equalized=equalized,
            clahe_enhanced=clahe_enhanced,
            sharpened=sharpened,
        )
