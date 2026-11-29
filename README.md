# AI-Powered Smart Surveillance and Object Detection System

An integrated **Computer Vision** application combining all core concepts from the Computer Vision syllabus into a unified surveillance pipeline runnable across **VS Code**, **Jupyter Notebook**, and **Google Colab**.

---

## Project Modules (9/9 Syllabus Requirements)

| # | Module | Key Techniques & Algorithms | Implementation |
|---|---|---|---|
| 1 | **Image Processing** | Loading, resizing, BGR-to-grayscale, Gaussian denoising, Histogram Equalization, CLAHE, sharpening | [image_processing.py](src/image_processing.py) |
| 2 | **Image Segmentation** | Sobel gradients, Canny edge detection, Otsu & Adaptive thresholding, morphological closing/opening, contour extraction | [segmentation.py](src/segmentation.py) |
| 3 | **Feature Extraction** | HOG descriptor + gradient visualization, ORB keypoints, normalized BGR histograms, Scikit-learn PCA + LinearSVC | [feature_extraction.py](src/feature_extraction.py) |
| 4 | **Face Detection** | Viola-Jones algorithm via OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`, `haarcascade_eye.xml`) + optional privacy blur | [face_detection.py](src/face_detection.py) |
| 5 | **Object Detection** | Multi-object detection & classification using Ultralytics YOLO (`yolov8n.pt`) with automatic OpenCV fallback offline | [object_detection.py](src/object_detection.py) |
| 6 | **Motion Detection** | Background subtraction (`MOG2`) + Dense Optical Flow (`Farneback` HSV visualization) + motion alerts | [motion_detection.py](src/motion_detection.py) |
| 7 | **Object Tracking** | Real-time Centroid multi-object tracker with unique IDs and trajectory trails across video frames | [object_tracking.py](src/object_tracking.py) |
| 8 | **OCR Integration** | Tesseract OCR (`pytesseract`) with upscaling, bilateral denoising, and Otsu binarization for plates/signage | [ocr_integration.py](src/ocr_integration.py) |
| 9 | **Dashboard & Visualization** | 9-panel Matplotlib analytics dashboard + interactive Flask Web Surveillance Dashboard | [dashboard.py](src/dashboard.py) |

---

## Project Folder Structure

```text
computer vision project/
├── .vscode/
│   ├── launch.json                              # One-click F5 debug configurations
│   └── settings.json
├── docs/
│   └── PROJECT_REPORT.md                        # Academic project report & viva guide
├── notebooks/
│   ├── Smart_Surveillance_System_Jupyter.ipynb  # Local Jupyter / VS Code notebook
│   └── Smart_Surveillance_System_Colab.ipynb    # Self-contained Google Colab notebook
├── src/
│   ├── __init__.py
│   ├── image_processing.py                      # Module 1
│   ├── segmentation.py                          # Module 2
│   ├── feature_extraction.py                    # Module 3
│   ├── face_detection.py                        # Module 4
│   ├── object_detection.py                      # Module 5
│   ├── motion_detection.py                      # Module 6
│   ├── object_tracking.py                       # Module 7
│   ├── ocr_integration.py                       # Module 8
│   ├── dashboard.py                             # Module 9
│   ├── pipeline.py                              # Unified image & video pipeline
│   └── sample_generator.py                      # Synthetic street/gate/plate generator
├── main.py                                      # Unified CLI entry point
├── requirements.txt
└── README.md
```

---

## Setup & Execution Guide

### 1. VS Code (Local Python / Terminal)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. (Optional for Module 8) Install Tesseract OCR for Windows
# winget install UB-Mannheim.TesseractOCR
```

Run from VS Code Terminal or press **F5** using `.vscode/launch.json`:

```powershell
# Full 9-module demo (generates synthetic sample image, plate, video, and dashboard)
python main.py --mode demo

# Analyze a custom image
python main.py --mode image --input path/to/image.jpg

# Process a video file with tracking & motion detection
python main.py --mode video --input path/to/video.mp4 --show

# Real-time webcam surveillance
python main.py --mode webcam

# Launch the interactive Flask Web Dashboard (http://127.0.0.1:5000)
python main.py --mode dashboard
```

### 2. Jupyter Notebook (Local / VS Code Notebook Editor)

1. Open [Smart_Surveillance_System_Jupyter.ipynb](notebooks/Smart_Surveillance_System_Jupyter.ipynb) in JupyterLab or VS Code.
2. Select your `.venv` Python kernel.
3. Run all cells sequentially to inspect every module's intermediate images and metrics inline.

### 3. Google Colab (Cloud Execution with GPU & Tesseract)

1. Open [Google Colab](https://colab.research.google.com/) and upload [Smart_Surveillance_System_Colab.ipynb](notebooks/Smart_Surveillance_System_Colab.ipynb).
2. *(Optional)* Enable GPU: **Runtime -> Change runtime type -> T4 GPU**.
3. Click **Runtime -> Run all**.
   - Step 0 installs `tesseract-ocr`, `ultralytics`, `pytesseract`, and `opencv-python-headless`.
   - Step 1 generates test media automatically (or lets you upload your own images/videos via `google.colab.files.upload()`).
   - Steps 1–9 run every Computer Vision algorithm inline and render the final analytics dashboard.
