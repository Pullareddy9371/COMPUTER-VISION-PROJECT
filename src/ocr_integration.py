"""Module 8: OCR Integration using Tesseract OCR and OpenCV Text Preprocessing."""

from dataclasses import dataclass
import shutil
from typing import List, Tuple

import cv2
import numpy as np

try:
    import pytesseract  # type: ignore

    PYTESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    PYTESSERACT_AVAILABLE = False


@dataclass
class OCRResult:
    """Extracted text string, word bounding boxes, and preprocessed OCR input."""

    text: str
    word_boxes: List[Tuple[str, int, int, int, int, float]]
    preprocessed_image: np.ndarray
    annotated_image: np.ndarray
    backend: str


class OCRProcessor:
    """Extracts text from surveillance frames, signage, and license plates."""

    def __init__(self, psm: int = 6, min_confidence: float = 40.0) -> None:
        self.psm = psm
        self.min_confidence = min_confidence
        self.tesseract_bin = shutil.which("tesseract")

        # Common Windows installation fallback check
        if self.tesseract_bin is None:
            for candidate in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ):
                if shutil.which(candidate):
                    self.tesseract_bin = candidate
                    break

        if PYTESSERACT_AVAILABLE and self.tesseract_bin:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_bin

    @property
    def is_tesseract_ready(self) -> bool:
        """Return True when both pytesseract and the tesseract binary are available."""
        return bool(PYTESSERACT_AVAILABLE and self.tesseract_bin)

    @staticmethod
    def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
        """Upscale, denoise, and binarize image for higher OCR accuracy."""
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image.copy()
        )
        enlarged = cv2.resize(
            gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC
        )
        denoised = cv2.bilateralFilter(enlarged, 9, 75, 75)
        _, binary = cv2.threshold(
            denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    def extract_text(self, image: np.ndarray) -> OCRResult:
        """Run OCR extraction on an image or cropped ROI."""
        preprocessed = self.preprocess_for_ocr(image)
        annotated = image.copy()
        word_boxes: List[Tuple[str, int, int, int, int, float]] = []

        if self.is_tesseract_ready:
            config = f"--oem 3 --psm {self.psm}"
            data = pytesseract.image_to_data(
                preprocessed,
                config=config,
                output_type=pytesseract.Output.DICT,
            )
            scale = 1.5
            tokens: List[str] = []
            for idx, raw_word in enumerate(data["text"]):
                word = raw_word.strip()
                try:
                    conf = float(data["conf"][idx])
                except (ValueError, TypeError):
                    conf = -1.0
                if not word or conf < self.min_confidence:
                    continue
                x = int(data["left"][idx] / scale)
                y = int(data["top"][idx] / scale)
                w = int(data["width"][idx] / scale)
                h = int(data["height"][idx] / scale)
                word_boxes.append((word, x, y, w, h, conf))
                tokens.append(word)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 255), 2)
                cv2.putText(
                    annotated,
                    word,
                    (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    1,
                    cv2.LINE_AA,
                )

            text = " ".join(tokens).strip()
            if not text:
                text = pytesseract.image_to_string(preprocessed, config=config).strip()
            return OCRResult(
                text=text,
                word_boxes=word_boxes,
                preprocessed_image=preprocessed,
                annotated_image=annotated,
                backend="tesseract-ocr",
            )

        # Fallback text-region localization via MSER/Morphology when binary is absent
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image.copy()
        )
        grad = cv2.morphologyEx(
            gray,
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        connected = cv2.morphologyEx(
            bw,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)),
        )
        contours, _ = cv2.findContours(
            connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 25 and h > 10 and w / float(h) > 1.5:
                word_boxes.append(("TEXT_ROI", x, y, w, h, 0.0))
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 255), 2)

        fallback_msg = (
            f"[Tesseract not installed] Located {len(word_boxes)} text ROI(s). "
            "Install Tesseract OCR + pytesseract for character decoding."
        )
        return OCRResult(
            text=fallback_msg,
            word_boxes=word_boxes,
            preprocessed_image=preprocessed,
            annotated_image=annotated,
            backend="text-roi-fallback",
        )
