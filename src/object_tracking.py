"""Module 7: Real-Time Object Tracking (Centroid + Trajectory Trails)."""

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class TrackedObject:
    """Represents a uniquely identified object tracked across video frames."""

    object_id: int
    label: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    disappeared: int = 0
    history: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=32))


class CentroidTracker:
    """
    Lightweight real-time multi-object centroid tracker with trajectory trails.
    Associates bounding boxes across consecutive frames via minimum Euclidean
    centroid distance.
    """

    def __init__(
        self, max_disappeared: int = 20, max_distance: float = 80.0
    ) -> None:
        self.next_object_id = 1
        self.objects: "OrderedDict[int, TrackedObject]" = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(
        self, bbox: Tuple[int, int, int, int], label: str = "object"
    ) -> TrackedObject:
        """Assign a new track ID to an unmatched detection."""
        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2.0)
        cy = int((y1 + y2) / 2.0)
        track = TrackedObject(
            object_id=self.next_object_id,
            label=label,
            bbox=bbox,
            centroid=(cx, cy),
        )
        track.history.append((cx, cy))
        self.objects[self.next_object_id] = track
        self.next_object_id += 1
        return track

    def deregister(self, object_id: int) -> None:
        """Remove an object track after exceeding max_disappeared frames."""
        if object_id in self.objects:
            del self.objects[object_id]

    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], str]],
    ) -> Dict[int, TrackedObject]:
        """
        Update active tracks using a list of ((x1, y1, x2, y2), label) tuples.
        Returns the active OrderedDict mapping track_id -> TrackedObject.
        """
        if len(detections) == 0:
            for obj_id in list(self.objects.keys()):
                self.objects[obj_id].disappeared += 1
                if self.objects[obj_id].disappeared > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        input_centroids = np.zeros((len(detections), 2), dtype="int")
        for idx, (bbox, _) in enumerate(detections):
            x1, y1, x2, y2 = bbox
            input_centroids[idx] = (int((x1 + x2) / 2.0), int((y1 + y2) / 2.0))

        if len(self.objects) == 0:
            for bbox, label in detections:
                self.register(bbox, label)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = np.array(
            [self.objects[oid].centroid for oid in object_ids]
        )

        # Pairwise Euclidean distance matrix: shape (N_existing, N_new)
        diff = object_centroids[:, np.newaxis, :] - input_centroids[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            obj_id = object_ids[row]
            bbox, label = detections[col]
            centroid = (int(input_centroids[col][0]), int(input_centroids[col][1]))

            self.objects[obj_id].bbox = bbox
            self.objects[obj_id].label = label
            self.objects[obj_id].centroid = centroid
            self.objects[obj_id].disappeared = 0
            self.objects[obj_id].history.append(centroid)

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(dist_matrix.shape[0])) - used_rows
        unused_cols = set(range(dist_matrix.shape[1])) - used_cols

        for row in unused_rows:
            obj_id = object_ids[row]
            self.objects[obj_id].disappeared += 1
            if self.objects[obj_id].disappeared > self.max_disappeared:
                self.deregister(obj_id)

        for col in unused_cols:
            bbox, label = detections[col]
            self.register(bbox, label)

        return self.objects

    @staticmethod
    def draw_tracks(
        frame: np.ndarray, tracks: Dict[int, TrackedObject]
    ) -> np.ndarray:
        """Draw track IDs, bounding boxes, centroids, and motion trails."""
        annotated = frame.copy()
        for obj_id, track in tracks.items():
            x1, y1, x2, y2 = track.bbox
            cx, cy = track.centroid
            color = (
                int((obj_id * 73) % 200 + 55),
                int((obj_id * 151) % 200 + 55),
                int((obj_id * 211) % 200 + 55),
            )
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (cx, cy), 4, color, -1)
            cv2.putText(
                annotated,
                f"ID {obj_id}: {track.label}",
                (x1, max(16, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

            pts = list(track.history)
            for i in range(1, len(pts)):
                thickness = max(1, int(np.sqrt(32 / float(i + 1))))
                cv2.line(annotated, pts[i - 1], pts[i], color, thickness)

        return annotated
