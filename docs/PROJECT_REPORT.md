# Project Report: AI-Powered Smart Surveillance and Object Detection System

## 1. Abstract
Modern surveillance systems require automated visual intelligence to convert raw camera feeds into actionable security insights. The **AI-Powered Smart Surveillance and Object Detection System** is an integrated Computer Vision application uniting classical image processing, segmentation, handcrafted descriptors, Haar Cascade face detection, deep learning object detection (YOLO), motion analysis, multi-object tracking, Optical Character Recognition (OCR), and visual analytics dashboards into a single cohesive pipeline.

---

## 2. Objectives
1. Implement a complete end-to-end Computer Vision pipeline covering classical through modern deep-learning techniques.
2. Enhance low-contrast or noisy surveillance frames prior to downstream analysis.
3. Segment foreground regions and extract invariant visual descriptors (HOG, ORB, Color Histograms) suitable for machine learning classification.
4. Detect human faces accurately using the Viola-Jones Haar Cascade framework with optional privacy-preserving anonymization.
5. Detect and classify multiple surveillance targets (people, vehicles, bags, etc.) using Ultralytics YOLO.
6. Monitor scene activity using MOG2 background subtraction and Farneback dense optical flow.
7. Maintain persistent identities for moving targets across video frames via real-time centroid tracking.
8. Extract textual metadata such as vehicle license plates and gate signage via Tesseract OCR.
9. Present processed frames, object counts, motion alerts, and OCR results in unified Matplotlib and Web dashboards.

---

## 3. System Architecture

```mermaid
flowchart TD
    A["Input Source (Image / Video / Webcam)"] --> B["1. Image Processing (Resize, Gray, Denoise, CLAHE)"]
    B --> C["2. Segmentation (Sobel, Canny, Otsu, Contours)"]
    B --> D["3. Feature Extraction (HOG, ORB, Histograms + SVM)"]
    B --> E["4. Face Detection (Haar Cascade + Privacy Blur)"]
    B --> F["5. Object Detection (Ultralytics YOLO)"]
    B --> G["6. Motion Detection (MOG2 + Farneback Optical Flow)"]
    F --> H["7. Object Tracking (Centroid Tracker + Trails)"]
    G --> H
    B --> I["8. OCR Integration (Tesseract + Binarization)"]
    C --> J["9. Dashboard & Visualization (Matplotlib + Flask UI)"]
    D --> J
    E --> J
    H --> J
    I --> J
```

---

## 4. Detailed Module Methodology

### Module 1: Image Processing (`src/image_processing.py`)
- **Resizing**: Standardizes arbitrary camera resolutions to `(640, 480)` using `INTER_AREA` for downsampling or `INTER_LINEAR` for upsampling.
- **Color Conversion & Noise Reduction**: Converts BGR to luminance grayscale and applies a `5x5` Gaussian filter to suppress sensor noise.
- **Contrast Enhancement**: Applies both global Histogram Equalization and **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to recover detail in shadowed surveillance zones, followed by convolution sharpening.

### Module 2: Image Segmentation (`src/segmentation.py`)
- **Edge Detection**: Computes directional intensity gradients via **Sobel X/Y** operators and multi-stage hysteresis edges via **Canny** (`low=50, high=150`).
- **Thresholding & Morphology**: Generates **Otsu** global and **Gaussian Adaptive** binary masks, refined with morphological closing and opening (`5x5` elliptical kernel).
- **Object Segmentation**: Extracts external contours above `400 px^2` to isolate foreground regions.

### Module 3: Feature Extraction (`src/feature_extraction.py`)
- **HOG (Histogram of Oriented Gradients)**: Computes a `3780`-dimensional descriptor over `(64, 128)` windows (`8x8` cells, `16x16` blocks, `9` orientation bins) and renders cell-wise dominant edge orientations.
- **ORB Keypoints & Color Histograms**: Extracts rotation-aware ORB keypoints and normalized 16-bin BGR channel histograms.
- **Scikit-learn Classification**: Combines `StandardScaler`, `PCA`, and `LinearSVC` on HOG descriptors to classify vertical pedestrian-like vs. horizontal vehicle-like silhouettes.

### Module 4: Face Detection (`src/face_detection.py`)
- Implements the **Viola-Jones** object detection framework using OpenCV's pre-trained `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`.
- Includes an optional `--privacy-blur` flag to blur detected faces for GDPR/privacy-compliant surveillance logging.

### Module 5: Object Detection (`src/object_detection.py`)
- Uses **Ultralytics YOLO** (`yolov8n.pt`) for real-time multi-class object detection and confidence scoring.
- Provides a graceful offline OpenCV fallback (HOG People Detector + contour aspect heuristic) so the pipeline remains testable even in environments without GPU or downloaded weights.

### Module 6: Motion Detection (`src/motion_detection.py`)
- **Background Subtraction (`MOG2`)**: Learns a Gaussian mixture background model (`history=200`, `detectShadows=True`) to separate moving foreground blobs and trigger motion alerts when active pixels exceed threshold.
- **Dense Optical Flow (`Farneback`)**: Computes per-pixel displacement vectors `(dx, dy)` between consecutive grayscale frames and maps motion direction to Hue and speed to Value in an HSV flow visualization.

### Module 7: Object Tracking (`src/object_tracking.py`)
- Implements a **Centroid Tracker** that computes pairwise Euclidean distances between existing track centroids and newly detected bounding boxes.
- Maintains unique Track IDs, handles temporary occlusion (`max_disappeared=15`), and renders 32-frame trajectory trails.

### Module 8: OCR Integration (`src/ocr_integration.py`)
- Preprocesses crops via `1.5x` bicubic upscaling, bilateral filtering (edge-preserving denoising), and Otsu thresholding.
- Invokes **Tesseract OCR** (`--oem 3 --psm 6`) to decode license plates, gate identifiers, and scene signage with word-level bounding boxes and confidence filtering.

### Module 9: Dashboard & Visualization (`src/dashboard.py`)
- **Static Analytics Dashboard**: Exports a high-resolution `3x3` Matplotlib summary figure displaying intermediate stages, object count bar charts, and OCR output.
- **Interactive Web Dashboard**: Runs a Flask web application (`http://127.0.0.1:5000`) allowing users to inspect the demo scene or upload custom images to view all 9 pipeline outputs interactively.

---

## 5. Technology Stack
- **Language**: Python 3.10+
- **Computer Vision**: OpenCV (`cv2`), Haar Cascade Classifier
- **Numerical & Visualization**: NumPy, Matplotlib, Pillow
- **Machine Learning**: Scikit-learn (`StandardScaler`, `PCA`, `LinearSVC`)
- **Deep Learning**: Ultralytics YOLO (`yolov8n.pt`)
- **OCR**: Tesseract OCR & `pytesseract`
- **Web UI & Notebooks**: Flask, Jupyter Notebook, Google Colab, VS Code

---

## 6. Future Enhancements
- Integrate **ByteTrack / DeepSORT** appearance embeddings for crowded-scene re-identification.
- Add automated license plate localization (YOLO plate detector) feeding directly into Tesseract OCR.
- Stream RTSP IP camera feeds and persist security alert events to SQLite / PostgreSQL with email or webhook notifications.
