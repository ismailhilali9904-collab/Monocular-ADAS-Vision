"""Run one offline experiment. Keep inference, reporting and rendering separate."""

import json
from contextlib import contextmanager
from itertools import chain, islice
from math import isfinite
from pathlib import Path

import cv2

from . import demo
from .camera import IMAGES
from .render import render
from .vision import assess, find_lane


@contextmanager
def inputs(path):
    """Yield a frame stream, nominal FPS, image flag and optional frame count. None selects the fixture."""
    if path is None:
        sky = demo.background()
        yield (demo.scene(i, sky) for i in range(demo.FRAMES)), demo.FPS, False, demo.FRAMES
        return
    if not path.is_file():
        raise FileNotFoundError(f"Missing input file {path}")
    if path.suffix.lower() in IMAGES:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if frame is None:
            raise ValueError(f"Cannot read {path}")
        yield iter([(frame, None)]), None, True, 1
        return
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("The video has no usable frame rate")

        def stream():
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield frame, None

        n = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        yield stream(), fps, False, int(n) if isfinite(n) and n > 0 else None
    finally:
        capture.release()


def new_directory(base):
    for i in range(10000):
        dest = base if i == 0 else base.with_name(f"{base.name}-{i}")
        try:
            dest.mkdir(parents=True)
            return dest
        except FileExistsError:
            continue
    raise FileExistsError(f"Choose another output directory for {base}")


def process(
    path=None,
    *,
    output=None,
    detector=None,
    camera=None,
    limit=None,
    car_width=1.80,
    threshold=0.15,
    view="forward",
    focus_id=None,
):
    """Write annotated media with matching JSONL records to a fresh directory."""
    synthetic = path is None
    if view not in ("forward", "roadside"):
        raise ValueError("Expected a forward or roadside view")
    if focus_id is not None and (focus_id < 1 or view != "roadside"):
        raise ValueError("--focus-id requires a positive track ID and --view roadside")
    if view == "roadside" and (synthetic or camera is not None or detector is None):
        raise ValueError("Roadside mode requires video and --weights with no camera calibration")
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive")
    if not isfinite(car_width) or car_width <= 0 or not 0 < threshold < 0.5:
        raise ValueError("Expected positive car width and offset threshold between 0 and 0.5")
    if synthetic and (detector or camera):
        raise ValueError("The synthetic demo defines its own boxes and intrinsics")
    if output is None:
        output = Path("outputs") / ("demo" if synthetic else path.stem)
    writer = None
    with inputs(path) as (source, fps, still, total):
        dashboard = None
        if view == "roadside":
            from .roadside import SIZE, Roadside

            if still:
                raise ValueError("Roadside tracking requires a video")
            if total and limit:
                total = min(limit, total)
            dashboard = Roadside(fps, total, focus_id)
        source = islice(source, limit)
        first = next(source, None)
        if first is None:
            raise ValueError("No decodable frames")
        h, w = first[0].shape[:2]
        fx = demo.FOCAL if synthetic else None
        maps = None
        if camera:
            maps, fx = camera.maps((w, h))
        folder = new_directory(Path(output))
        media = folder / ("annotated.jpg" if still else "annotated.mp4")
        try:
            if not still:
                # Some encoders silently drop an odd final row or column.
                writer = cv2.VideoWriter(
                    str(media),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    SIZE if dashboard else (w + w % 2, h + h % 2),
                )
                if not writer.isOpened():
                    raise RuntimeError("Cannot create an mp4v video using this OpenCV build")
            with (folder / "frames.jsonl").open("x", encoding="utf-8") as log:
                for index, (raw, boxes) in enumerate(chain([first], source)):
                    if raw.shape[:2] != (h, w):
                        raise ValueError("Frame dimensions changed in the video")
                    frame = cv2.remap(raw, *maps, cv2.INTER_LINEAR) if maps is not None else raw
                    lane = None if dashboard else find_lane(frame)
                    if boxes is None:
                        boxes = detector(frame, tracking=not still) if detector else []
                    report = assess(frame.shape, lane, boxes, fx, car_width, threshold)
                    report.update(
                        frame=index,
                        time_s=index / fps if fps else None,
                        size=[w, h],
                        synthetic=synthetic,
                        view=view,
                        fps=fps,
                        fx_px=fx,
                        car_width_m=car_width,
                        offset_threshold=threshold,
                        boxes_source="fixture" if synthetic else "yolo" if detector else "none",
                        lane_lines=[lane.left, lane.right] if lane else None,
                    )
                    drawn = (
                        dashboard.render(frame, report)
                        if dashboard
                        else render(frame, lane, report, synthetic)
                    )
                    if still:
                        if not cv2.imwrite(str(media), drawn):
                            raise OSError(f"Could not write {media}")
                    else:
                        if not dashboard and (h % 2 or w % 2):
                            drawn = cv2.copyMakeBorder(
                                drawn, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE
                            )
                        writer.write(drawn)
                    log.write(json.dumps(report, allow_nan=False) + "\n")
        finally:
            if writer is not None:
                writer.release()
        if not media.is_file() or media.stat().st_size == 0:
            raise RuntimeError("The output file is empty")
    return folder
