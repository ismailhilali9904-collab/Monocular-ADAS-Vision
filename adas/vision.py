"""Image-space inference. All outputs are experimental, with no actuator interface."""

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class Lane:
    # left/right lines in normalized x = slope * y + intercept coordinates
    left: tuple
    right: tuple

    def edges(self, y):
        return tuple(a * y + b for a, b in (self.left, self.right))

    def contains(self, x, y):
        lo, hi = self.edges(y)
        return 0.55 <= y <= 1 and lo < x < hi

    def offset(self):
        left, right = self.edges(0.90)
        return (0.50 - (left + right) / 2) / (right - left)


def find_lane(frame):
    """Estimate one straight corridor. Reject incomplete or implausible fits."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    mask = np.zeros_like(gray)
    vertices = np.array([[0.03, 0.99], [0.39, 0.55], [0.61, 0.55], [0.97, 0.99]])
    cv2.fillPoly(mask, [np.int32(vertices * (w, h))], 255)
    lines = cv2.HoughLinesP(
        cv2.bitwise_and(edges, mask),
        1,
        np.pi / 180,
        max(18, w // 24),
        minLineLength=max(16, h // 11),
        maxLineGap=max(10, h // 10),
    )
    if lines is None:
        return None
    sides = [[], []]
    for segment in np.asarray(lines).reshape(-1, 4):
        x, y, u, v = segment / np.array([w, h, w, h])
        if abs(v - y) < 0.045:
            continue
        slope = (u - x) / (v - y)
        if not 0.14 <= abs(slope) <= 1.5:
            continue
        x90 = x + slope * (0.9 - y)
        if (slope < 0 and 0.01 <= x90 < 0.49) or (slope > 0 and 0.51 < x90 <= 0.99):
            sides[int(slope > 0)].append((slope, x90, abs(v - y)))
    fits = []
    for side in sides:
        if not side:
            return None
        a, x90, weights = np.asarray(side).T
        near = np.abs(x90 - np.median(x90)) < 0.08
        if not near.any():
            return None
        slope, x = np.average([a[near], x90[near]], axis=1, weights=weights[near])
        fits.append((float(slope), float(x - 0.9 * slope)))
    lane = Lane(*fits)
    left, right = lane.edges(0.9)
    top_l, top_r = lane.edges(0.55)
    if not (0.19 < right - left < 0.94 and 0 < top_l < top_r < 1):
        return None
    return lane


@dataclass(frozen=True)
class Vehicle:
    label: str
    box: tuple
    track: int | None = None
    confidence: float | None = None


class Detector:
    def __init__(self, weights, confidence=0.40):
        if not weights.is_file():
            raise FileNotFoundError(f"Provide a local YOLO11n model at {weights}")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = confidence

    def __call__(self, frame, tracking=True):
        options = {
            "conf": self.confidence,
            "classes": [2, 3, 5, 7],
            "device": "cpu",
            "imgsz": 640,
            "verbose": False,
        }
        if tracking:
            result = self.model.track(frame, persist=True, tracker="bytetrack.yaml", **options)[0]
        else:
            result = self.model.predict(frame, **options)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Vehicle(result.names[int(cls)], tuple(map(float, xy)), tid, float(score))
            for xy, tid, cls, score in zip(
                boxes.xyxy.tolist(), ids, boxes.cls.tolist(), boxes.conf.tolist()
            )
        ]


def range_m(vehicle, image_width, fx, car_width=1.8):
    """Width prior for non-clipped cars only. No model for other classes."""
    x1, _, x2, _ = vehicle.box
    if (
        vehicle.label != "car"
        or fx is None
        or not isfinite(fx)
        or fx <= 0
        or not isfinite(car_width)
        or car_width <= 0
        or not 1 < x1 < x2 < image_width - 1
    ):
        return None
    return fx * car_width / (x2 - x1)


def proximity(distance):
    if distance is None:
        return "UNAVAILABLE"
    return "VERY CLOSE" if distance <= 8 else "CLOSE" if distance <= 15 else "ABOVE 15 M"


def assess(shape, lane, vehicles, fx=None, car_width=1.80, threshold=0.15):
    h, w = shape[:2]
    offset = lane.offset() if lane else None
    lane_state = (
        "UNAVAILABLE"
        if offset is None
        else "RIGHT OFFSET"
        if offset > threshold
        else "LEFT OFFSET"
        if offset < -threshold
        else "CENTER BAND"
    )
    rows = []
    for v in vehicles:
        x, _, u, y = v.box
        inside = lane.contains((x + u) / (2 * w), y / h) if lane else None
        distance = range_m(v, w, fx, car_width)
        rows.append(
            {
                "label": v.label,
                "box": v.box,
                "track": v.track,
                "confidence": v.confidence,
                "in_lane": inside,
                "estimate_m": distance,
            }
        )
    in_lane = [r for r in rows if r["in_lane"] and r["estimate_m"] is not None]
    target = min(in_lane, key=lambda r: r["estimate_m"], default=None)
    distance = target["estimate_m"] if target else None
    return {
        "offset_fraction": offset,
        "lane_state": lane_state,
        "proximity": proximity(distance),
        "nearest_car_m": distance,
        "vehicles": rows,
    }
