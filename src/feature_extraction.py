"""Module 3: Feature Extraction (HOG, ORB keypoints, Color Histograms, Scikit-learn)."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass
class FeatureExtractionResult:
    """Extracted feature vectors, visualizations, and descriptor statistics."""

    hog_vector: np.ndarray
    hog_visualization: np.ndarray
    orb_keypoint_image: np.ndarray
    orb_keypoint_count: int
    color_histogram: np.ndarray
    feature_summary: Dict[str, float]


class FeatureExtractor:
    """Extracts HOG, ORB, and color descriptors and supports Scikit-learn classification."""

    def __init__(
        self,
        hog_win_size: Tuple[int, int] = (64, 128),
        orb_features: int = 300,
    ) -> None:
        self.hog_win_size = hog_win_size
        self.hog = (
            cv2.HOGDescriptor(
                _winSize=hog_win_size,
                _blockSize=(16, 16),
                _blockStride=(8, 8),
                _cellSize=(8, 8),
                _nbins=9,
            )
            if hasattr(cv2, "HOGDescriptor")
            else None
        )
        self.orb = cv2.ORB_create(nfeatures=orb_features)

    @staticmethod
    def _compute_hog_numpy(gray_resized: np.ndarray, cell_size: int = 8, nbins: int = 9) -> np.ndarray:
        """Pure NumPy + Sobel HOG fallback when cv2.HOGDescriptor is unavailable (e.g. OpenCV 5 alpha)."""
        gx = cv2.Sobel(gray_resized.astype(np.float32), cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(gray_resized.astype(np.float32), cv2.CV_32F, 0, 1, ksize=1)
        mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        angle = np.mod(angle, 180.0)

        h, w = gray_resized.shape
        n_cells_y = h // cell_size
        n_cells_x = w // cell_size
        hist_grid = np.zeros((n_cells_y, n_cells_x, nbins), dtype=np.float32)
        bin_width = 180.0 / nbins

        for cy in range(n_cells_y):
            y0, y1 = cy * cell_size, (cy + 1) * cell_size
            for cx in range(n_cells_x):
                x0, x1 = cx * cell_size, (cx + 1) * cell_size
                c_mag = mag[y0:y1, x0:x1].ravel()
                c_ang = angle[y0:y1, x0:x1].ravel()
                bin_idx = np.clip((c_ang / bin_width).astype(int), 0, nbins - 1)
                np.add.at(hist_grid[cy, cx], bin_idx, c_mag)

        blocks: List[np.ndarray] = []
        for by in range(n_cells_y - 1):
            for bx in range(n_cells_x - 1):
                block = hist_grid[by : by + 2, bx : bx + 2].ravel()
                norm = np.sqrt(np.sum(block ** 2) + 1e-6)
                blocks.append(block / norm)
        return np.concatenate(blocks) if blocks else hist_grid.ravel()

    def compute_hog(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute HOG descriptor vector and build a visual gradient orientation map."""
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image.copy()
        )
        resized = cv2.resize(gray, self.hog_win_size)
        if self.hog is not None:
            descriptor = self.hog.compute(resized).flatten()
        else:
            descriptor = self._compute_hog_numpy(resized)

        # Render cell-wise gradient orientations for clear visual interpretation
        gx = cv2.Sobel(resized.astype(np.float32), cv2.CV_32F, 1, 0, ksize=1)
        gy = cv2.Sobel(resized.astype(np.float32), cv2.CV_32F, 0, 1, ksize=1)
        mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

        vis_scale = 4
        h, w = resized.shape
        canvas = np.zeros((h * vis_scale, w * vis_scale), dtype=np.uint8)
        cell = 8
        max_mag = float(np.max(mag)) or 1.0

        for cy in range(0, h, cell):
            for cx in range(0, w, cell):
                cell_mag = mag[cy : cy + cell, cx : cx + cell]
                cell_ang = angle[cy : cy + cell, cx : cx + cell]
                mean_mag = float(np.mean(cell_mag)) / max_mag
                if mean_mag < 0.02:
                    continue
                dominant_angle = float(np.mean(cell_ang)) * np.pi / 180.0
                center_x = int((cx + cell / 2) * vis_scale)
                center_y = int((cy + cell / 2) * vis_scale)
                radius = int(max(4, (cell * vis_scale / 2) * min(1.0, mean_mag * 4.5)))
                dx = int(radius * np.cos(dominant_angle))
                dy = int(radius * np.sin(dominant_angle))
                intensity = int(min(255, 110 + 145 * min(1.0, mean_mag * 3.0)))
                cv2.line(
                    canvas,
                    (center_x - dx, center_y - dy),
                    (center_x + dx, center_y + dy),
                    intensity,
                    2,
                    cv2.LINE_AA,
                )

        hog_vis = cv2.applyColorMap(canvas, cv2.COLORMAP_INFERNO)
        return descriptor, hog_vis

    def compute_orb(self, image: np.ndarray) -> Tuple[np.ndarray, int]:
        """Detect ORB keypoints and render them onto a copy of the input image."""
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )
        keypoints, _ = self.orb.detectAndCompute(gray, None)
        kp_img = cv2.drawKeypoints(
            image if image.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
            keypoints,
            None,
            color=(0, 255, 128),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        return kp_img, len(keypoints)

    @staticmethod
    def compute_color_histogram(image: np.ndarray, bins: int = 16) -> np.ndarray:
        """Compute normalized BGR color histogram descriptor."""
        if image.ndim == 2:
            hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
            cv2.normalize(hist, hist)
            return hist.flatten()

        histograms: List[np.ndarray] = []
        for channel in range(3):
            hist = cv2.calcHist([image], [channel], None, [bins], [0, 256])
            cv2.normalize(hist, hist)
            histograms.append(hist.flatten())
        return np.concatenate(histograms)

    def extract(self, image: np.ndarray) -> FeatureExtractionResult:
        """Extract HOG, ORB, and color histogram descriptors for an image."""
        hog_vec, hog_vis = self.compute_hog(image)
        orb_img, orb_count = self.compute_orb(image)
        color_hist = self.compute_color_histogram(image)
        summary = {
            "hog_dim": float(hog_vec.size),
            "hog_mean": float(np.mean(hog_vec)),
            "hog_std": float(np.std(hog_vec)),
            "orb_keypoints": float(orb_count),
            "color_hist_dim": float(color_hist.size),
        }
        return FeatureExtractionResult(
            hog_vector=hog_vec,
            hog_visualization=hog_vis,
            orb_keypoint_image=orb_img,
            orb_keypoint_count=orb_count,
            color_histogram=color_hist,
            feature_summary=summary,
        )

    def train_hog_svm_demo(self, samples_per_class: int = 30) -> Dict[str, float]:
        """
        Train a lightweight Scikit-learn HOG + PCA + LinearSVC classifier on
        synthesized surveillance patch archetypes (person-like vertical silhouettes
        vs. vehicle-like horizontal shapes) to demonstrate syllabus ML integration.
        """
        rng = np.random.default_rng(42)
        features: List[np.ndarray] = []
        labels: List[int] = []

        for label in (0, 1):
            for _ in range(samples_per_class):
                patch = rng.integers(20, 60, size=(128, 64), dtype=np.uint8)
                if label == 0:  # Vertical pedestrian-like silhouette
                    cx = int(rng.integers(22, 42))
                    cv2.circle(patch, (cx, 28), 10, 215, -1)
                    cv2.rectangle(patch, (cx - 10, 40), (cx + 10, 96), 200, -1)
                else:  # Horizontal vehicle-like silhouette
                    cy = int(rng.integers(50, 80))
                    cv2.rectangle(patch, (8, cy - 16), (56, cy + 16), 220, -1)
                    cv2.circle(patch, (18, cy + 18), 6, 170, -1)
                    cv2.circle(patch, (46, cy + 18), 6, 170, -1)

                hog_vec, _ = self.compute_hog(patch)
                features.append(hog_vec)
                labels.append(label)

        X = np.vstack(features)
        y = np.array(labels)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        n_comp = min(20, X_train_s.shape[0], X_train_s.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        X_train_p = pca.fit_transform(X_train_s)
        X_test_p = pca.transform(X_test_s)

        clf = LinearSVC(random_state=42)
        clf.fit(X_train_p, y_train)
        preds = clf.predict(X_test_p)

        return {
            "samples": float(len(y)),
            "hog_dimensions": float(X.shape[1]),
            "pca_components": float(n_comp),
            "test_accuracy": float(accuracy_score(y_test, preds)),
        }
