"""Synthetic surveillance test image & video generator for zero-setup demos."""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _draw_surveillance_background(width: int = 640, height: int = 480) -> np.ndarray:
    """Draw a static street/gate background with signage for OCR and tracking tests."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky / wall gradient
    for y in range(height // 2):
        val = int(45 + 40 * (y / (height / 2)))
        frame[y, :] = (val + 25, val + 10, val)

    # Pavement / road
    frame[height // 2 :, :] = (58, 60, 64)
    cv2.line(frame, (0, height // 2), (width, height // 2), (180, 180, 180), 2)
    for x in range(20, width, 70):
        cv2.rectangle(frame, (x, int(height * 0.72)), (x + 35, int(height * 0.74)), (220, 220, 190), -1)

    # Gate signboard for OCR
    cv2.rectangle(frame, (20, 22), (245, 78), (245, 245, 245), -1)
    cv2.rectangle(frame, (20, 22), (245, 78), (30, 30, 30), 2)
    cv2.putText(
        frame,
        "SEC GATE 04",
        (32, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    # Building silhouette on right
    cv2.rectangle(frame, (470, 50), (620, 240), (85, 92, 105), -1)
    for wy in range(70, 210, 40):
        for wx in range(490, 600, 38):
            cv2.rectangle(frame, (wx, wy), (wx + 22, wy + 24), (170, 210, 235), -1)
    return frame


def _draw_person(frame: np.ndarray, cx: int, cy: int) -> None:
    """Draw a stylized pedestrian figure."""
    cv2.circle(frame, (cx, cy - 38), 14, (195, 165, 145), -1)
    # Subtle facial landmarks for visual detail
    cv2.circle(frame, (cx - 5, cy - 41), 2, (40, 40, 40), -1)
    cv2.circle(frame, (cx + 5, cy - 41), 2, (40, 40, 40), -1)
    cv2.rectangle(frame, (cx - 14, cy - 22), (cx + 14, cy + 25), (40, 160, 90), -1)
    cv2.rectangle(frame, (cx - 12, cy + 25), (cx - 2, cy + 60), (45, 65, 120), -1)
    cv2.rectangle(frame, (cx + 2, cy + 25), (cx + 12, cy + 60), (45, 65, 120), -1)


def _draw_vehicle(frame: np.ndarray, x: int, y: int, plate: str = "CV-2026") -> None:
    """Draw a stylized vehicle with a visible number plate."""
    cv2.rectangle(frame, (x, y), (x + 150, y + 58), (45, 95, 210), -1)
    cv2.rectangle(frame, (x + 25, y - 28), (x + 122, y), (65, 120, 230), -1)
    cv2.rectangle(frame, (x + 34, y - 22), (x + 70, y - 4), (190, 225, 240), -1)
    cv2.rectangle(frame, (x + 78, y - 22), (x + 114, y - 4), (190, 225, 240), -1)
    cv2.circle(frame, (x + 32, y + 58), 16, (25, 25, 25), -1)
    cv2.circle(frame, (x + 118, y + 58), 16, (25, 25, 25), -1)
    # Plate
    cv2.rectangle(frame, (x + 42, y + 26), (x + 112, y + 48), (245, 245, 245), -1)
    cv2.putText(
        frame,
        plate,
        (x + 46, y + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (15, 15, 15),
        1,
        cv2.LINE_AA,
    )


def ensure_sample_assets(data_dir: Path | str = "data") -> Tuple[Path, Path, Path]:
    """Generate sample scene image, OCR plate image, and surveillance video if absent."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    scene_path = data_path / "sample_scene.png"
    plate_path = data_path / "sample_plate.png"
    video_path = data_path / "sample_surveillance.mp4"

    if not scene_path.exists():
        scene = _draw_surveillance_background()
        _draw_person(scene, 145, 295)
        _draw_vehicle(scene, 310, 315, plate="CV-2026")
        cv2.imwrite(str(scene_path), scene)

    if not plate_path.exists():
        plate_img = np.full((180, 520, 3), 240, dtype=np.uint8)
        cv2.rectangle(plate_img, (15, 15), (505, 165), (25, 25, 25), 4)
        cv2.putText(
            plate_img,
            "KA 01 CV 2026",
            (42, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.7,
            (15, 15, 15),
            4,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(plate_path), plate_img)

    if not video_path.exists():
        width, height, fps = 640, 480, 15
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
        base = _draw_surveillance_background(width, height)
        for frame_idx in range(60):
            frame = base.copy()
            px = 60 + frame_idx * 7
            vx = 480 - frame_idx * 6
            if 20 < px < width - 20:
                _draw_person(frame, px, 290)
            if -150 < vx < width:
                _draw_vehicle(frame, vx, 325, plate="CV-2026")
            cv2.putText(
                frame,
                f"CAM-01 | FRAME {frame_idx + 1:03d}",
                (380, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (230, 230, 230),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
        writer.release()

    return scene_path, plate_path, video_path
