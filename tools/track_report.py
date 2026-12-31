"""Convert roadside JSON Lines into a per-frame CSV for reviewing a selected ID."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


def export_report(log, dest, track_id):
    if track_id < 1:
        raise ValueError("A positive track ID is required")
    occurrences = Counter()
    counts = []
    output = []
    with log.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            item = json.loads(line)
            if item["frame"] != i or item.get("view") != "roadside":
                raise ValueError("Expected consecutive roadside video records starting at frame 0")
            active = {v["track"]: v for v in item["vehicles"] if v["track"] is not None}
            if len(active) != item["active_tracks"]:
                raise ValueError(f"Track count mismatch in frame {i}")
            counts.append(len(active))
            occurrences.update(active.keys())
            target = active.get(track_id)
            fields = [""] * 5
            if target:
                conf = target["confidence"]
                fields = [
                    *(round(c, 2) for c in target["box"]),
                    round(conf, 5) if conf is not None else "",
                ]
            output.append(
                [
                    i,
                    round(item["time_s"], 6),
                    len(active),
                    track_id,
                    int(target is not None),
                    *fields,
                ]
            )
    if not output:
        raise ValueError("The input is empty")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "frame",
                "time_s",
                "active_tracks",
                "selected_id",
                "present",
                "x1_px",
                "y1_px",
                "x2_px",
                "y2_px",
                "confidence",
            ]
        )
        writer.writerows(output)
    return {
        "frames": len(counts),
        "minimum": min(counts),
        "median": median(counts),
        "maximum": max(counts),
        "mean": round(mean(counts), 3),
        "id_count": len(occurrences),
        "selected_id": track_id,
        "frames_with_id": occurrences[track_id],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--track", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/track.csv"))
    args = parser.parse_args()
    try:
        print(json.dumps(export_report(args.log, args.output, args.track), indent=2))
    except (ValueError, KeyError, OSError) as e:
        parser.error(str(e))
