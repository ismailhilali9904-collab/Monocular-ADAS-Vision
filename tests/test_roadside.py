"""Roadside mode and log tests using deterministic detector substitutes."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from adas.pipeline import process
from adas.roadside import Focus
from adas.vision import Vehicle
from tools.track_report import export_report


def row(frame, track=6, conf=0.75):
    return {
        "frame": frame,
        "size": [320, 180],
        "time_s": frame / 10,
        "view": "roadside",
        "vehicles": [{"track": track, "box": [60, 60, 140, 145], "confidence": conf}],
    }


def fake(frame, tracking):
    if not tracking:
        raise AssertionError("Roadside analysis must keep the tracker on")
    return [Vehicle("car", (60, 60, 140, 145), 6, 0.75)]


class RoadsideTests(unittest.TestCase):
    def test_reserve_id_across_missing_frames(self):
        focus = Focus(10, 6)
        for frame, track in enumerate([6, 11, 11, 11, 6]):
            report = row(frame, track)
            focus.update(report)
            self.assertEqual(report["active_tracks"], 1)
            if track == 6:
                self.assertEqual(report["focus"][0]["track"], 6)
            else:
                self.assertIsNone(report["focus"][0])
                self.assertEqual(report["focus"][1]["track"], 11)

    def test_half_second_score_window(self):
        focus = Focus(4, 6)
        for i, s in enumerate([0.2, 0.6, 0.9]):
            r = row(i, 6, s)
            focus.update(r)
        self.assertAlmostEqual(r["focus"][0]["confidence_mean"], 0.75)

    def test_no_id_no_stale_box(self):
        focus = Focus(60)
        focus.update(row(0))
        r = row(1, None)
        self.assertFalse(focus.update(r))
        self.assertEqual(r["focus"], [None] * 3)
        self.assertEqual(r["active_tracks"], 0)

    def test_reject_incompatible_inputs(self):
        with TemporaryDirectory() as temp:
            image = Path(temp) / "input.png"
            cv2.imwrite(str(image), np.zeros((180, 320, 3), np.uint8))
            for options in [
                {"view": "roadside"},
                {"focus_id": 6},
                {"view": "roadside", "detector": fake},
                {"view": "roadside", "camera": object(), "detector": fake},
            ]:
                with self.assertRaises(ValueError):
                    process(image, **options)

    def test_roadside_video_and_csv(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "input.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 180))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(3):
                    writer.write(np.zeros((180, 320, 3), np.uint8))
            finally:
                writer.release()
            with patch(
                "adas.pipeline.find_lane", side_effect=AssertionError("Unexpected lane fit")
            ):
                folder = process(
                    path, output=root / "example", detector=fake, view="roadside", focus_id=6
                )
            log = folder / "frames.jsonl"
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            for r in rows:
                self.assertIsNone(r["offset_fraction"])
                self.assertIsNone(r["nearest_car_m"])
                self.assertIsNone(r["vehicles"][0]["in_lane"])
                self.assertIsNone(r["vehicles"][0]["estimate_m"])
                self.assertEqual(r["size"], [320, 180])
                self.assertEqual(r["active_tracks"], 1)
            vid = cv2.VideoCapture(str(folder / "annotated.mp4"))
            try:
                self.assertEqual(vid.read()[1].shape[:2], (1080, 1920))
            finally:
                vid.release()
            dest = root / "results.csv"
            summary = export_report(log, dest, 6)
            self.assertEqual(summary["frames_with_id"], 3)
            self.assertEqual(summary["id_count"], 1)
            with dest.open() as source:
                self.assertEqual(list(csv.DictReader(source))[2]["x1_px"], "60")
            with self.assertRaises(FileExistsError):
                export_report(log, dest, 6)

    def test_missing_id_remains_empty_in_csv(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "frames.jsonl"
            dest = path.with_suffix(".csv")
            r = row(0, 5)
            Focus(10).update(r)
            path.write_text(json.dumps(r))
            summary = export_report(path, dest, 6)
            self.assertEqual(summary["frames_with_id"], 0)
            with dest.open() as source:
                self.assertEqual(next(csv.DictReader(source))["confidence"], "")
