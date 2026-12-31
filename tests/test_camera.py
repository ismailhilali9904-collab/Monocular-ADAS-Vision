"""Calibration and metadata contracts, independent of any personal image files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from adas.camera import Camera, calibrate, grid

REFERENCE = Path(__file__).resolve().parents[1] / "calibration" / "calibration_results.npz"


def draw_boards(directory):
    # Project a flat 8 x 7 board (7 x 6 internal corners) at five known poses.
    cells = (np.indices((7, 8)).sum(axis=0) % 2).astype(np.uint8) * 255
    board = cv2.resize(cells, (640, 560), interpolation=cv2.INTER_NEAREST)
    corners = np.float32([[-120, -105, 0], [120, -105, 0], [120, 105, 0], [-120, 105, 0]])
    source = np.float32([[0, 0], [639, 0], [639, 559], [0, 559]])
    k = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    poses = [
        (0.1, -0.2, 0.04),
        (-0.3, 0.1, -0.12),
        (0.3, 0.4, 0.15),
        (-0.2, -0.25, 0.2),
        (0.1, 0.25, 0.05),
    ]
    for i, pose in enumerate(poses):
        pixels, _ = cv2.projectPoints(
            corners, np.array(pose), np.array([12.0 * i - 25, 10.0, 430.0 + i * 20]), k, None
        )
        transform = cv2.getPerspectiveTransform(source, pixels.reshape(4, 2))
        frame = cv2.warpPerspective(board, transform, (640, 480), borderValue=224)
        cv2.imwrite(str(directory / f"board{i}.png"), frame)


class CameraTests(unittest.TestCase):
    def test_42_corner_grid(self):
        points = grid()
        self.assertEqual(points.shape, (42, 3))
        np.testing.assert_array_equal(points[-1], [180, 150, 0])

    def test_bad_dimensions(self):
        for value in [0, -1, float("nan")]:
            with self.assertRaises(ValueError):
                grid(square_mm=value)

    def test_reference_is_preserved(self):
        reference = Camera.load(REFERENCE)
        self.assertAlmostEqual(reference.mean, 0.16068554, places=6)
        self.assertAlmostEqual(reference.rms, 0.18182659, places=6)
        self.assertAlmostEqual(reference.K[0, 0], 534.64804225)
        self.assertIsNone(reference.size)
        with self.assertRaisesRegex(ValueError, "Missing image size"):
            reference.maps((640, 480))

    def test_uniform_scaling_only(self):
        sample = Camera(
            np.array([[300, 0, 160], [0, 301, 120], [0, 0, 1]], float),
            np.zeros(5),
            (320, 240),
            0,
            0,
        )
        maps, fx = sample.maps((640, 480))
        self.assertEqual(fx, 600.0)
        self.assertEqual(maps[0].shape, (480, 640))
        with self.assertRaisesRegex(ValueError, "Aspect ratio"):
            sample.maps((640, 360))

    def test_invalid_calibration(self):
        with TemporaryDirectory() as td:
            dest = Path(td) / "bad.npz"
            np.savez(dest, camera_matrix=np.zeros((3, 3)), dist_coeffs=np.zeros(5))
            with self.assertRaises(ValueError):
                Camera.load(dest)

    def test_too_few_views(self):
        with TemporaryDirectory() as td, self.assertRaisesRegex(ValueError, "three usable"):
            calibrate(Path(td), Path(td) / "camera.npz")

    def test_projected_checkerboards(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            draw_boards(folder)
            dest = folder / "camera.npz"
            camera = calibrate(folder, dest)
            with np.load(dest, allow_pickle=False) as data:
                self.assertEqual(int(data["n_views"]), 5)
                self.assertEqual(tuple(data["board"]), (7, 6))
            self.assertEqual(camera.size, (640, 480))
            self.assertLess(camera.mean, 0.8)
            self.assertLessEqual(camera.mean, camera.rms + 1e-5)
            self.assertAlmostEqual(camera.K[0, 0], 600, delta=30)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                Camera.load(dest, size=(800, 600))
            with self.assertRaises(FileExistsError):
                calibrate(folder, dest)
