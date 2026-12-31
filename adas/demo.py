"""Deterministic pinhole scene for regression tests, without a detector or network."""

import math

import cv2
import numpy as np

from .vision import Vehicle

W, H, FOCAL = 960, 540, 750.0
HORIZON = 254
FPS, FRAMES = 18, 144


def background():
    """Fixed skyline, analytically specified road, markings added per frame."""
    colors = np.array(
        [[55, 31, 23], [140, 99, 87], [130, 173, 255], [68, 57, 60], [51, 45, 43], [30, 28, 28]]
    )
    y = np.arange(H)
    out = np.zeros((H, W, 3), np.uint8)
    for i in range(3):
        out[:, :, i] = np.interp(y, [0, 120, 230, 254, 350, H], colors[:, i])[:, None]
    cv2.circle(out, (708, 198), 37, (184, 222, 255), -1, cv2.LINE_AA)
    rng = np.random.default_rng(332)
    for layer, shade in enumerate([(115, 114, 162), (101, 86, 114), (74, 65, 77)]):
        pts = [(0, HORIZON)]
        for x in range(0, W + 20, 20):
            height = int(
                188 + 17 * layer + 38 * math.sin(3.14 * x / W) + 14 * math.sin(0.023 * x + layer)
            )
            pts.append((x, min(249, height + int(rng.normal(0, 6)))))
        cv2.fillPoly(out, [np.int32(pts + [(W, HORIZON)])], shade)
    for x in range(0, W, 18):
        height = int(rng.uniform(8, 19) + abs(W / 2 - x) * rng.random() * 0.12)
        cv2.rectangle(out, (x, HORIZON - height), (x + 16, HORIZON), (62, 51, 54), -1)
        for j in range(5, height - 4, 8):
            if rng.random() < 0.4:
                cv2.rectangle(
                    out,
                    (x + 4, HORIZON - height + j),
                    (x + 9, HORIZON - height + j + 1),
                    (111, 145, 195),
                    -1,
                )
    return out


def scene(i, sky):
    """Return raw pixels and exact synthetic boxes. Never run the detector here."""
    im = sky.copy()
    t = i / FRAMES
    move = 0.23 * math.sin(2 * math.pi * t) ** 3
    center = 0.5 * W

    def project(x, depth, height=0):
        return (
            round(center + (x - move * 3.6) * FOCAL / depth),
            round(HORIZON + (1.45 - height) * FOCAL / depth),
        )

    def stripe(x, dz, end, width, color, height=0):
        pts = [
            project(x + dx, z, height)
            for dx, z in [(-width / 2, dz), (width / 2, dz), (width / 2, end), (-width / 2, end)]
        ]
        cv2.fillConvexPoly(im, np.int32(pts), color, cv2.LINE_AA)

    for side in (-1, 1):
        stripe(1.8 * side, 3, 100, 0.105, (242, 242, 241))
        stripe(5.2 * side, 3, 100, 0.12, (85, 164, 221))
        for z in np.arange(2 + (1 - (t * 6 % 1)) * 8, 114, 8):
            stripe(4.1 * side, z, z + 3, 0.10, (168, 164, 161))
        for j in range(12):
            z = 7 + j * 11 - (t * 44) % 11
            if z < 4:
                continue
            x = 5.6 * side
            thick = max(1, round(30 / z))
            cv2.line(im, project(x, z), project(x, z, 3.8), (55, 44, 41), thick, cv2.LINE_AA)
            cv2.line(
                im,
                project(x, z, 3.8),
                project(x * 0.84, z, 3.8),
                (80, 75, 73),
                thick + 1,
                cv2.LINE_AA,
            )
            cv2.line(
                im,
                project(x * 0.90, z, 3.78),
                project(x * 0.84, z, 3.78),
                (182, 229, 252),
                thick,
                cv2.LINE_AA,
            )

    def car(x, z, number, body):
        cx, low = project(x, z)
        size = FOCAL * 1.8 / z

        def point(u, v):
            return round(cx + u * size), round(low + v * size)

        def area(coords, color):
            cv2.fillPoly(im, [np.int32([point(*p) for p in coords])], color, cv2.LINE_AA)

        def rect(x1, y1, x2, y2, col):
            cv2.rectangle(im, point(x1, y1), point(x2, y2), col, -1, cv2.LINE_AA)

        black = (27, 20, 20)
        cv2.ellipse(
            im, (cx, low), (int(size * 0.62), round(size * 0.045)), 0, 0, 360, (32, 28, 28), -1
        )
        for s in [-1, 1]:
            rect(0.32 * s, -0.18, 0.46 * s, 0, black)
        area(
            [
                (-0.46, -0.055),
                (-0.50, -0.16),
                (-0.50, -0.39),
                (-0.39, -0.49),
                (-0.31, -0.675),
                (-0.21, -0.71),
                (0.21, -0.71),
                (0.31, -0.675),
                (0.39, -0.49),
                (0.50, -0.39),
                (0.50, -0.16),
                (0.46, -0.055),
            ],
            body,
        )
        area([(-0.34, -0.47), (-0.27, -0.65), (0.27, -0.65), (0.34, -0.47)], (52, 39, 37))
        rect(-0.22, -0.57, 0.22, -0.56, (89, 73, 72))
        rect(-0.49, -0.40, 0.49, -0.28, black)
        rect(-0.46, -0.355, 0.46, -0.345, (36, 50, 209))
        for s in [-1, 1]:
            rect(0.23 * s, -0.39, 0.48 * s, -0.32, (37, 51, 244))
            rect(0.30 * s, -0.37, 0.47 * s, -0.35, (156, 197, 255))
        rect(-0.11, -0.25, 0.11, -0.165, (228, 224, 224))
        rect(-0.4, -0.12, 0.4, -0.068, black)
        return Vehicle("car", (cx - size / 2, low - 0.71 * size, cx + size / 2, low), number)

    lead_z = 15.5 + 9 * math.cos(2 * math.pi * t)
    vehicles = [car(0, lead_z, 7, (197, 187, 177)), car(3.6, 12.5, 12, (144, 100, 67))]
    return im, vehicles
