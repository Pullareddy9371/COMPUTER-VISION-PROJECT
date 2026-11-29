"""AI-Powered Smart Surveillance and Object Detection System package."""

from .image_processing import ImageProcessor, ImageProcessingResult
from .segmentation import ImageSegmenter, SegmentationResult
from .feature_extraction import FeatureExtractor, FeatureExtractionResult
from .face_detection import FaceDetector, FaceDetectionResult
from .object_detection import ObjectDetector, Detection, ObjectDetectionResult
from .motion_detection import MotionDetector, MotionResult
from .object_tracking import CentroidTracker, TrackedObject
from .ocr_integration import OCRProcessor, OCRResult

__all__ = [
    "ImageProcessor",
    "ImageProcessingResult",
    "ImageSegmenter",
    "SegmentationResult",
    "FeatureExtractor",
    "FeatureExtractionResult",
    "FaceDetector",
    "FaceDetectionResult",
    "ObjectDetector",
    "Detection",
    "ObjectDetectionResult",
    "MotionDetector",
    "MotionResult",
    "CentroidTracker",
    "TrackedObject",
    "OCRProcessor",
    "OCRResult",
]
