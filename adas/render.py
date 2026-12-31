"""Overlay on a copy. The source frame never contains our UI at inference time."""

import cv2
import numpy as np

MINT, AMBER, RED = (184, 228, 44), (78, 174, 255), (49, 78, 255)
INK, WHITE, GRAY = (27, 20, 18), (247, 247, 247), (183, 175, 170)


def render(frame, lane, report, synthetic=False):
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.32, min(w / 960, h / 540))

    def text(s, x, y, size=0.6, color=WHITE, thick=1):
        cv2.putText(
            out,
            str(s),
            (int(x), int(y)),
            cv2.FONT_HERSHEY_SIMPLEX,
            size * scale,
            color,
            max(1, round(thick * scale)),
            cv2.LINE_AA,
        )

    state = report["lane_state"]
    tint = AMBER if "OFFSET" in state else MINT if lane else GRAY
    dist = report["nearest_car_m"]
    risk = (
        RED
        if report["proximity"] == "VERY CLOSE"
        else AMBER
        if report["proximity"] == "CLOSE"
        else WHITE
    )
    if lane:

        def pair(y):
            return [(int(x * w), int(y * h)) for x in lane.edges(y)]

        top, bottom = pair(0.55), pair(0.9)
        layer = out.copy()
        cv2.fillConvexPoly(layer, np.int32([top[0], top[1], bottom[1], bottom[0]]), tint)
        cv2.addWeighted(layer, 0.13, out, 0.87, 0, out)
        for start, end in zip(top, bottom):
            cv2.line(out, start, end, tint, max(2, round(scale * 4)), cv2.LINE_AA)
        cv2.line(out, *bottom, tint, max(1, round(scale * 2)), cv2.LINE_AA)
        cx, y = (bottom[0][0] + bottom[1][0]) // 2, bottom[0][1]
        cv2.circle(out, (cx, y), max(3, round(7 * scale)), tint, -1, cv2.LINE_AA)
        cv2.line(out, (w // 2, y - 12), (w // 2, y + 12), WHITE, 3)
    for obj in report["vehicles"]:
        x, y, u, v = map(round, obj["box"])
        color = risk if obj["in_lane"] and obj["estimate_m"] == dist and dist else GRAY
        cv2.rectangle(out, (x, y), (u, v), color, max(1, round(2 * scale)), cv2.LINE_AA)
        label = obj["label"].upper()
        if obj["track"] is not None:
            label += f" #{obj['track']}"
        if obj["estimate_m"] is not None:
            label += f"  ~{obj['estimate_m']:.1f} m"
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.51 * scale, 1)[0][0]
        px = max(0, min(x, w - tw - round(16 * scale)))
        py = max(round(110 * scale), y - 2)
        cv2.rectangle(out, (px, py - int(26 * scale)), (px + tw + round(15 * scale), py), INK, -1)
        text(label, px + 6 * scale, py - 7 * scale, 0.51, color)
    bar = int(79 * scale)
    out[:bar] = INK
    status = report["proximity"] if dist is None else f"~{dist:.1f} m  /  {report['proximity']}"
    offset = report["offset_fraction"]
    value = "0%" if offset is None or abs(offset) < 0.005 else f"{offset:+.0%}"
    lane_reading = state if offset is None else f"{value}  /  {state}"
    items = [
        (0.024, "MONOCULAR ADAS", "SYNTHETIC" if synthetic else "OFFLINE", AMBER),
        (0.284, "LANE OFFSET", lane_reading, tint),
        (0.65, "IN-LANE CAR", status, risk),
    ]
    for x, label, value, color in items:
        text(label, x * w, 27 * scale, 0.49, GRAY)
        text(value, x * w, 57 * scale, 0.69, color, 2)
    out[h - round(34 * scale) :] = INK
    text(
        "SIMULATED BOXES    /    OPENCV LANE FIT"
        if synthetic
        else "OFFLINE ANALYSIS    /    WIDTH-BASED ESTIMATES",
        0.025 * w,
        h - 10 * scale,
        0.47,
        GRAY,
    )
    text("ISMAIL HILALI", 0.837 * w, h - 10 * scale, 0.48, WHITE)
    return out
