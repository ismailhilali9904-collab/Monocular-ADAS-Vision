"""Review vehicle tracks from a fixed camera, with no ego lane or range estimates."""

from collections import deque
from functools import lru_cache
from statistics import mean

import cv2
import numpy as np

# BGR palette. Colors denote three display slots, never a distance or alert level.
INK = (25, 17, 10)
PANEL = (37, 27, 17)
LINE = (64, 51, 36)
LIGHT = (248, 245, 238)
MUTED = (190, 170, 150)
MINT = (182, 238, 64)
BLUE = (255, 193, 107)
GOLD = (94, 197, 255)
COLORS = (MINT, GOLD, BLUE)
SIZE = (1920, 1080)
LEFT, TOP, W, H = 42, 126, 1440, 810


@lru_cache(maxsize=40)
def _font(size, bold):
    """Use available local fonts. Fall back to OpenCV when Pillow is absent."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    names = (
        ("Inter_700Bold.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")
        if bold
        else ("Inter_400Regular.ttf", "segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return None


@lru_cache(maxsize=512)
def _mask(text, size, bold):
    font = _font(size, bold)
    if font is None:
        thick = 2 if bold else 1
        scale = size / 32
        (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        mask = np.zeros((h + baseline + 6, w + 6), np.uint8)
        cv2.putText(
            mask, text, (3, h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA
        )
        return mask, h + 2
    data, origin = font.getmask2(text, mode="L", anchor="ls")
    return np.asarray(data, dtype=np.uint8).reshape(data.size[::-1]), -origin[1]


def label(out, s, x, y, size, color=LIGHT, bold=False, right=False):
    mask, baseline = _mask(str(s), size, bold)
    h, w = mask.shape
    x = max(0, min(x - w if right else x, out.shape[1] - w))
    y = max(0, min(y - baseline, out.shape[0] - h))
    dest = out[y : y + h, x : x + w]
    alpha = mask[..., None].astype(np.float32) / 255
    dest[:] = dest * (1 - alpha) + np.asarray(color, np.float32) * alpha


def box_area(item):
    x, y, u, v = item["box"]
    return (u - x) * (v - y)


def overlap(a, b):
    x, y, u, v = a["box"]
    l, t, r, d = b["box"]
    return (
        max(0, min(u, r) - max(x, l))
        * max(0, min(v, d) - max(y, t))
        / max(1, min(box_area(a), box_area(b)))
    )


class Focus:
    """Retain slot IDs briefly through a missed detection. Never draw a stale box."""

    def __init__(self, fps, pinned=None):
        self.pinned = pinned
        self.slots = [pinned] + [None] * (len(COLORS) - 1)
        self.last = {}
        self.hold = max(1, round(fps * 0.13))
        self.window = max(1, round(fps * 0.5))
        self.scores = {}

    def update(self, report):
        frame = report["frame"]
        w, h = report["size"]
        active = {v["track"]: v for v in report["vehicles"] if v["track"] is not None}
        for key, v in active.items():
            if frame - self.last.get(key, frame) > self.hold:
                self.scores.pop(key, None)
            self.last[key] = frame
            history = self.scores.setdefault(key, deque(maxlen=self.window))
            if v["confidence"] is not None:
                history.append((frame, v["confidence"]))
            while history and history[0][0] <= frame - self.window:
                history.popleft()
        for i, key in enumerate(self.slots):
            if key is not None and key != self.pinned and frame - self.last[key] > self.hold:
                self.slots[i] = None
        for key in list(self.last):
            if frame - self.last[key] > self.hold:
                del self.last[key], self.scores[key]
        for key, obj in sorted(active.items(), key=lambda p: box_area(p[1]), reverse=True):
            if None not in self.slots:
                break
            x, y, u, v = obj["box"]
            if (
                key in self.slots
                or min(x, y, w - u, h - v) < max(2, h * 0.012)
                or box_area(obj) < w * h * 0.003
            ):
                continue
            if any(overlap(obj, active[k]) > 0.23 for k in self.slots if k in active):
                continue
            self.slots[self.slots.index(None)] = key
        focus = []
        for key in self.slots:
            if key not in active:
                focus.append(None)
            else:
                scores = self.scores[key]
                focus.append(
                    {
                        "track": key,
                        "confidence_mean": mean(p[1] for p in scores) if scores else None,
                    }
                )
        report.update(active_tracks=len(active), focus=focus)
        return active


def soften(view, box):
    """Reduce detail around likely plate locations for presentation. No privacy guarantee."""
    x, y, u, v = box
    w, h = u - x, v - y
    if min(w, h) < 45 or h < 0.67 * w:
        return
    # A partially visible vehicle can have a high box bottom as it leaves the frame.
    a, b = max(0, round(x + 0.29 * w)), round(u - 0.29 * w)
    top = round(y + 0.68 * h)
    low = round(y + 0.89 * h) if v < view.shape[0] - 10 else v
    region = view[top:low, a:b]
    if region.size:
        blurred = cv2.blur(region, (max(9, w // 10), max(7, h // 14)))
        cv2.blur(blurred, (max(7, w // 12), max(5, h // 16)), dst=region)


def outline(canvas, box, color, selected):
    x, y, u, v = box
    length = max(4, min(30, (u - x) // 4, (v - y) // 4))
    if selected:
        cv2.rectangle(canvas, (x, y), (u, v), color, 2, cv2.LINE_AA)
    for px, dx in [(x, 1), (u, -1)]:
        for py, dy in [(y, 1), (v, -1)]:
            points = np.int32([(px + dx * length, py), (px, py), (px, py + dy * length)])
            cv2.polylines(canvas, [points], False, color, 5 if selected else 2, cv2.LINE_AA)


class Roadside:
    """Render a 1080p data display. All coordinates in the log stay in source pixels."""

    def __init__(self, fps, total, pinned=None):
        self.fps = fps
        self.total = total
        self.focus = Focus(fps, pinned)
        self.counts = deque(maxlen=max(2, round(4 * fps)))
        self.base = np.full((SIZE[1], SIZE[0], 3), INK, np.uint8)
        out = self.base
        for j in range(3):
            x = 47 + j * 20
            cv2.fillConvexPoly(
                out,
                np.int32([(x, 80), (x + 13, 80), (x + 29, 39), (x + 16, 39)]),
                MINT if j != 1 else LIGHT,
                cv2.LINE_AA,
            )
        label(out, "Vehicle tracking", 141, 80, 52, LIGHT, True)
        cv2.line(out, (608, 40), (608, 81), LINE, 2)
        label(out, "YOLO11n  /  ByteTrack", 647, 73, 31, MUTED)
        label(out, "ISMAIL HILALI", 1877, 71, 28, LIGHT, True, True)
        cv2.rectangle(out, (1514, TOP), (1878, TOP + H), PANEL, -1)
        label(out, "TRACKS IN VIEW", 1540, 184, 26, MUTED, True)
        label(out, "Last 4 seconds", 1540, 434, 24, MUTED)
        cv2.line(out, (1540, 473), (1852, 473), LINE, 2)
        label(out, "Selected tracks", 1540, 535, 34, LIGHT, True)
        label(out, "Mean score over 0.5 s", 1540, 580, 25, MUTED)
        label(out, "FIXED CAMERA", 42, 1020, 28, LIGHT, True)

    def render(self, frame, report):
        out = self.base.copy()
        active = self.focus.update(report)
        index = report["frame"]
        self.counts.append(len(active))
        w, h = report["size"]
        scale = min(W / w, H / h)
        dw, dh = round(w * scale), round(h * scale)
        x0, y0 = LEFT + (W - dw) // 2, TOP + (H - dh) // 2
        view = out[y0 : y0 + dh, x0 : x0 + dw]
        cv2.resize(frame, (dw, dh), dst=view, interpolation=cv2.INTER_LINEAR)
        mapped = {}
        for key, v in active.items():
            box = tuple(
                max(0, min(round(c * scale), (dh if j % 2 else dw) - 1))
                for j, c in enumerate(v["box"])
            )
            mapped[key] = box
            soften(view, box)
        for key, box in mapped.items():
            if key not in self.focus.slots:
                outline(view, box, (236, 229, 217), False)
        label(out, f"{len(active):02d}", 1538, 301, 103, MINT, True)
        cv2.line(out, (1540, 387), (1852, 387), LINE, 2)
        peak = max(20, max(self.counts))
        coords = np.int32(
            [
                (1540 + round(i * 310 / (self.counts.maxlen - 1)), 387 - round(n / peak * 65))
                for i, n in enumerate(self.counts)
            ]
        )
        cv2.polylines(out, [coords], False, MINT, 3, cv2.LINE_AA)
        cv2.circle(out, tuple(coords[-1]), 6, MINT, -1, cv2.LINE_AA)
        for j, slot in enumerate(report["focus"]):
            y = 659 + j * 105
            color = COLORS[j]
            cv2.rectangle(out, (1540, y + 18), (1850, y + 25), LINE, -1)
            if slot is None:
                label(out, "--", 1540, y, 32, MUTED)
                continue
            key = slot["track"]
            value = slot["confidence_mean"]
            x, t, u, b = mapped[key]
            outline(view, (x, t, u, b), color, True)
            tag = f"ID {key:02d}"
            tw = _mask(tag, 25, True)[0].shape[1] + 23
            px, py = min(x, dw - tw), t - 40 if t >= 40 else t
            cv2.rectangle(view, (px, py), (px + tw, py + 40), color, -1)
            label(view, tag, px + 11, py + 30, 25, INK, True)
            label(out, tag, 1540, y, 34, color, True)
            if value is not None:
                label(out, f"{value:.0%}", 1850, y, 32, LIGHT, True, True)
                cv2.rectangle(out, (1540, y + 18), (1540 + round(310 * value), y + 25), color, -1)
        if self.total:
            end = 330 + round(1145 * min(1, (index + 1) / self.total))
            cv2.line(out, (330, 1010), (1475, 1010), LINE, 6)
            cv2.line(out, (330, 1010), (end, 1010), MINT, 6)
            cv2.circle(out, (end, 1010), 8, MINT, -1, cv2.LINE_AA)
        label(out, f"{index / self.fps:05.2f} s", 1540, 1020, 28, LIGHT, True)
        label(out, f"F {index + 1:04d}", 1876, 1020, 28, MUTED, True, True)
        return out
