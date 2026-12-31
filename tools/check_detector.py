"""Optional CPU integration check. Run as python -m tools.check_detector yolo11n.pt."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from adas.pipeline import process
from adas.vision import Detector


def check(weights):
    from ultralytics.utils import ASSETS

    sample = ASSETS / "bus.jpg"
    frame = cv2.imread(str(sample))
    if frame is None:
        raise FileNotFoundError("This check needs the bus.jpg sample from the Ultralytics package")
    detector = Detector(weights)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        clip = base / "repeat.mp4"
        writer = cv2.VideoWriter(
            str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, frame.shape[:2][::-1]
        )
        if not writer.isOpened():
            raise RuntimeError("No mp4v encoder")
        try:
            for _ in range(3):
                writer.write(frame)
        finally:
            writer.release()
        folder = process(clip, output=base / "test", detector=detector)
        reports = [json.loads(row) for row in (folder / "frames.jsonl").read_text().splitlines()]
        ids = []
        for report in reports:
            buses = [v for v in report["vehicles"] if v["label"] == "bus"]
            if not buses or buses[0]["estimate_m"] is not None:
                raise AssertionError("Expected bus detection with no car-width estimate")
            ids.append(buses[0]["track"])
        if len(ids) != 3 or None in ids or len(set(ids)) != 1:
            raise AssertionError(f"Expected a consistent ID in three repeated frames, got {ids}")
        print(
            f"One bus track across the three repeated frames, ID {ids[0]}. No bus range assigned."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    check(parser.parse_args().weights)
