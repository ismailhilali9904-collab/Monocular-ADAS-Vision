"""Checkerboard calibration, validation and rectification for offline video."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BOARD = (7, 6)  # inner corners, across then down
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def grid(board=BOARD, square_mm=30.0):
    if min(board) < 2 or not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("Invalid checkerboard dimensions")
    nx, ny = board
    points = np.zeros((nx * ny, 3), np.float32)
    points[:, :2] = np.mgrid[:nx, :ny].T.reshape(-1, 2) * square_mm
    return points


@dataclass
class Camera:
    K: np.ndarray
    distortion: np.ndarray
    size: tuple | None
    mean: float
    rms: float

    @classmethod
    def load(cls, path, size=None):
        with np.load(path, allow_pickle=False) as z:
            k = np.array(z["camera_matrix"], dtype=float)
            d = np.array(z["dist_coeffs"], dtype=float).reshape(-1)
            if (
                k.shape != (3, 3)
                or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], (0, 0, 1))
                or not np.isfinite(d).all()
                or d.size not in (4, 5, 8, 12, 14)
            ):
                raise ValueError("Invalid camera parameters")
            if "image_size" in z:
                stored = tuple(map(int, z["image_size"]))
                if size and stored != tuple(size):
                    raise ValueError("Supplied size conflicts with the calibration metadata")
                size = stored
            if size is not None and (len(size) != 2 or min(size) <= 0):
                raise ValueError("Invalid calibration size")
            return cls(k, d, size, float(z["reprojection_error"]), float(z["rms_error"]))

    def maps(self, frame_size):
        if self.size is None:
            raise ValueError(
                "Missing image size. Supply --calibration-size WIDTHxHEIGHT only if known."
            )
        w, h = frame_size
        w0, h0 = self.size
        if w * h0 != h * w0:
            raise ValueError(
                "Aspect ratio mismatch. Use uncropped footage from the calibrated camera."
            )
        k = np.diag([w / w0, h / h0, 1.0]) @ self.K
        maps = cv2.initUndistortRectifyMap(k, self.distortion, None, k, (w, h), cv2.CV_32FC1)
        return maps, float(k[0, 0])


def calibrate(folder, destination, square_mm=30.0, board=BOARD):
    """Save both error definitions and the native image size. Never overwrite the reference."""
    if destination.exists():
        raise FileExistsError(f"Choose a new calibration path, {destination} already exists")
    ref = grid(board, square_mm)
    objects, corners = [], []
    size = None
    images = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in IMAGES]
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if gray is None:
            print(f"Unreadable image: {path.name}")
            continue
        found, pts = cv2.findChessboardCorners(gray, board)
        if not found:
            print(f"No complete board: {path.name}")
            continue
        if size and size != gray.shape[::-1]:
            raise ValueError("Checkerboard images have different resolutions")
        size = gray.shape[::-1]
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners.append(cv2.cornerSubPix(gray, pts, (11, 11), (-1, -1), criteria))
        objects.append(ref.copy())
    if len(objects) < 3:
        raise ValueError(
            "Need at least three usable views. Check inner corner counts and lighting."
        )
    rms, k, d, rotations, translations = cv2.calibrateCamera(objects, corners, size, None, None)
    errors = []
    for observed, r, t in zip(corners, rotations, translations):
        projected = cv2.projectPoints(ref, r, t, k, d)[0]
        errors.extend(np.linalg.norm(projected.reshape(-1, 2) - observed.reshape(-1, 2), axis=1))
    if not np.isfinite([rms, *errors]).all() or not np.isfinite(d).all():
        raise ValueError("Unstable calibration. Use more diverse checkerboard poses.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as f:
        np.savez(
            f,
            camera_matrix=k,
            dist_coeffs=d,
            image_size=size,
            board=board,
            square_mm=square_mm,
            rms_error=rms,
            reprojection_error=np.mean(errors),
            n_views=len(objects),
            n_images=len(images),
        )
    print(f"Accepted {len(objects)}/{len(images)} images. Wrote {destination}")
    return Camera.load(destination)
