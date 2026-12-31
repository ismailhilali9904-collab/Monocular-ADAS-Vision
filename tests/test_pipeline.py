import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from adas.pipeline import process
from adas.vision import Detector
from main import main


class PipelineTests(unittest.TestCase):
    def test_video_and_log(self):
        with TemporaryDirectory() as td:
            folder = Path(td) / "demo"
            main(["demo", "--limit", "3", "--output", str(folder)])
            records = (folder / "frames.jsonl").read_text().splitlines()
            rows = [json.loads(line) for line in records]
            self.assertEqual([row["frame"] for row in rows], [0, 1, 2])
            self.assertTrue(all(row["boxes_source"] == "fixture" for row in rows))
            stream = cv2.VideoCapture(str(folder / "annotated.mp4"))
            try:
                for _ in range(3):
                    self.assertTrue(stream.read()[0])
                self.assertFalse(stream.read()[0])
            finally:
                stream.release()

    def test_lanes_only_preserves_previous_output(self):
        with TemporaryDirectory() as td:
            src = Path(td) / "still.png"
            cv2.imwrite(str(src), np.zeros((360, 640, 3), np.uint8))
            dest = Path(td) / "trial"
            folder = process(src, output=dest)
            report = json.loads((folder / "frames.jsonl").read_text())
            self.assertEqual(report["lane_state"], "UNAVAILABLE")
            self.assertEqual(report["boxes_source"], "none")
            self.assertFalse(report["synthetic"])
            self.assertTrue((folder / "annotated.jpg").is_file())
            self.assertNotEqual(process(src, output=dest), folder)

    def test_missing_inputs(self):
        with TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                process(Path(td) / "missing.png")
            with self.assertRaises(FileNotFoundError):
                Detector(Path(td) / "missing.pt")

    def test_bad_options(self):
        for opts in [{"limit": 0}, {"car_width": -1}, {"threshold": 0.6}]:
            with self.assertRaises(ValueError):
                process(**opts)

    def test_local_video_sample(self):
        from tools.export_clip import export

        with TemporaryDirectory() as td:
            temp = Path(td)
            raw = process(output=temp / "demo", limit=9) / "annotated.mp4"
            sample = temp / "sample.mp4"
            self.assertEqual(export(raw, sample, start=0, seconds=0.25), 4)
            check = cv2.VideoCapture(str(sample))
            try:
                self.assertEqual(check.read()[1].shape[:2], (540, 960))
            finally:
                check.release()
            with self.assertRaises(FileExistsError):
                export(raw, sample)
