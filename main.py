"""Command-line interface for the Monocular ADAS Lab."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import cv2

from adas.camera import BOARD, Camera, calibrate
from adas.pipeline import process
from adas.vision import Detector

REFERENCE = Path(__file__).resolve().parent / "calibration" / "calibration_results.npz"


def dimensions(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if min(w, h) > 0:
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected positive dimensions such as 7x6")


def show(cam):
    print("Camera matrix (px)\n", cam.K)
    print("Distortion", cam.distortion)
    print("Native width and height", cam.size or "unknown")
    print(f"Mean reprojection error {cam.mean:.6f} px | RMS {cam.rms:.6f} px")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Monocular ADAS Lab | offline experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the built-in road simulation")
    inspect = commands.add_parser("inspect", help="Print calibration results")
    inspect.add_argument("file", nargs="?", type=Path, default=REFERENCE)
    calib = commands.add_parser("calibrate", help="Calibrate from checkerboard images")
    calib.add_argument("images", type=Path)
    calib.add_argument("--board", type=dimensions, default=BOARD, help="Inner corners, e.g. 7x6")
    calib.add_argument("--square-mm", type=float, default=30.0)
    calib.add_argument("--output", type=Path, default=Path("outputs/camera.npz"))
    analyze = commands.add_parser("analyze", help="Analyze a local image or video")
    analyze.add_argument("input", type=Path)
    analyze.add_argument("--weights", type=Path, help="Local yolo11n.pt. Omit for lanes only.")
    analyze.add_argument(
        "--view",
        choices=("forward", "roadside"),
        default="forward",
        help="Use roadside for fixed camera tracking only. Requires --weights and a video.",
    )
    analyze.add_argument(
        "--focus-id", type=int, help="Reserve the first color for one roadside track ID"
    )
    analyze.add_argument("--confidence", type=float, default=0.4)
    analyze.add_argument(
        "--calibration", type=Path, help="Same-camera .npz for rectification and range"
    )
    analyze.add_argument(
        "--calibration-size", type=dimensions, help="Native WIDTHxHEIGHT if missing in .npz"
    )
    analyze.add_argument(
        "--car-width", type=float, default=1.80, help="Assumed car width in metres"
    )
    analyze.add_argument(
        "--threshold", type=float, default=0.15, help="Offset as fraction of lane width"
    )
    for sub in (demo, analyze):
        sub.add_argument("--output", type=Path, help="New output directory")
        sub.add_argument("--limit", type=int, help="Maximum frames to process")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    try:
        if args.command == "inspect":
            show(Camera.load(args.file))
        elif args.command == "calibrate":
            show(calibrate(args.images, args.output, args.square_mm, args.board))
        elif args.command == "demo":
            print("Synthetic run saved in", process(output=args.output, limit=args.limit))
        else:
            if args.calibration_size and not args.calibration:
                parser.error("--calibration-size requires --calibration")
            if args.view == "roadside" and (args.calibration or not args.weights):
                parser.error("--view roadside requires --weights and excludes --calibration")
            camera = (
                Camera.load(args.calibration, args.calibration_size) if args.calibration else None
            )
            detector = Detector(args.weights, args.confidence) if args.weights else None
            folder = process(
                args.input,
                output=args.output,
                detector=detector,
                camera=camera,
                limit=args.limit,
                car_width=args.car_width,
                threshold=args.threshold,
                view=args.view,
                focus_id=args.focus_id,
            )
            print("Analysis saved in", folder)
    except (OSError, KeyError, ValueError, RuntimeError, ImportError, BadZipFile, cv2.error) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
