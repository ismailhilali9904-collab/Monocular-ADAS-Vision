import math
import unittest
from collections import Counter

import cv2
import numpy as np

from adas.demo import FOCAL, FRAMES, background, scene
from adas.vision import Lane, Vehicle, assess, find_lane, proximity, range_m

SHAPE = (500, 1000, 3)
CORRIDOR = Lane((0, 0.3), (0, 0.7))
CAR = Vehicle("car", (455, 250, 545, 400), 7)
NEIGHBOUR = Vehicle("car", (710, 230, 890, 400), 12)


class VisionTests(unittest.TestCase):
    def test_blank_scene(self):
        self.assertIsNone(find_lane(np.zeros(SHAPE, np.uint8)))

    def test_signed_offsets(self):
        for x, expected in [(0.1, "RIGHT OFFSET"), (0.3, "CENTER BAND"), (0.5, "LEFT OFFSET")]:
            self.assertEqual(assess(SHAPE, Lane((0, x), (0, x + 0.4)), [])["lane_state"], expected)

    def test_pinhole_formula(self):
        self.assertAlmostEqual(range_m(CAR, 1000, 500), 10.0)
        self.assertAlmostEqual(range_m(CAR, 1000, 500, 1.62), 9.0)

    def test_no_shared_width_for_other_classes(self):
        for label in ("truck", "bus", "motorcycle"):
            self.assertIsNone(range_m(Vehicle(label, CAR.box), 1000, 500))

    def test_reject_partial_or_degenerate_width(self):
        for x1, x2 in [(0, 120), (910, 999), (500, 500), (700, 600)]:
            self.assertIsNone(range_m(Vehicle("car", (x1, 100, x2, 400)), 1000, 500))

    def test_invalid_or_missing_focal_length(self):
        for fx in [None, 0, -1, math.nan]:
            self.assertIsNone(range_m(CAR, 1000, fx))

    def test_nearer_neighbour_excluded(self):
        r = assess(SHAPE, CORRIDOR, [NEIGHBOUR, CAR], 500)
        self.assertAlmostEqual(r["vehicles"][0]["estimate_m"], 5.0)
        self.assertFalse(r["vehicles"][0]["in_lane"])
        self.assertAlmostEqual(r["nearest_car_m"], 10.0)
        self.assertEqual(r["proximity"], "CLOSE")

    def test_missing_evidence(self):
        for lane, cars, focal in [
            (None, [CAR], 500),
            (CORRIDOR, [CAR], None),
            (CORRIDOR, [], 500),
            (CORRIDOR, [NEIGHBOUR], 500),
        ]:
            r = assess(SHAPE, lane, cars, focal)
            self.assertIsNone(r["nearest_car_m"])
            self.assertEqual(r["proximity"], "UNAVAILABLE")

    def test_boundaries(self):
        self.assertEqual(
            [proximity(z) for z in (8, 8.1, 15, 15.1)],
            ["VERY CLOSE", "CLOSE", "CLOSE", "ABOVE 15 M"],
        )

    def test_full_synthetic_loop(self):
        cv2.setNumThreads(1)
        sky = background()
        states = Counter()
        for i in range(FRAMES):
            frame, boxes = scene(i, sky)
            r = assess(frame.shape, find_lane(frame), boxes, FOCAL)
            self.assertEqual([row["in_lane"] for row in r["vehicles"]], [True, False], f"frame {i}")
            self.assertAlmostEqual(
                r["nearest_car_m"], 15.5 + 9 * math.cos(2 * math.pi * i / FRAMES)
            )
            states.update([r["proximity"], r["lane_state"]])
        self.assertEqual(
            set(states),
            {"LEFT OFFSET", "CENTER BAND", "RIGHT OFFSET", "VERY CLOSE", "CLOSE", "ABOVE 15 M"},
        )
