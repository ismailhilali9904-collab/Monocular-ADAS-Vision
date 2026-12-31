# Validation notes

[Return to the project](../README.md)

The tests separate three questions. Does the geometry behave as expected? Can the detector and tracker process a clip? How accurate is the system on a real road? The first two have reproducible checks. Road accuracy remains unmeasured.

## Test record

| Check | Input | Observed result |
| --- | --- | --- |
| Core suite | Clean Python 3.12 environment, NumPy 2.3.5, OpenCV 5.1.0.95 | 28 tests passed on Linux CPU |
| Roadside video | Eight-second fixed-camera recording, 480 frames | 8 to 16 active IDs per frame, median 13. One selected ID was present in every frame. |
| Synthetic lane and target selection | 144 rendered frames at 960 × 540, 18 fps | The in-lane car was selected in 144 frames. All three offset states and all three proximity bands appeared. |
| Calibration regression | Five generated poses of a planar board with a known pinhole camera | All five views were accepted. The test checks focal length, error consistency and stored size. |
| Original calibration file | Existing camera matrix and error fields | Values read successfully. The source board photos were unavailable for an independent refit. |
| Optional detector and tracker | One bus photograph repeated across three frames | One bus track kept the same ID. No car-width range was assigned to the bus. |
| Archived scripts | Substitute images and short clips in an isolated copy, display calls disabled | 20 scripts completed without uncaught exceptions, including the menu exit path. The check did not assess display quality or the original videos. |

Run `python -m unittest discover -s tests -v` from the root. The suite includes [camera tests](../tests/test_camera.py), [lane and target tests](../tests/test_vision.py), [media and log checks](../tests/test_pipeline.py) and [roadside regression cases](../tests/test_roadside.py).

## Fixed camera recording

The [preview](roadside.gif) shows the output from a stationary camera above a divided motorway. The detector ran once per decoded frame. The [CSV](roadside.csv) was exported from the full roadside JSON Lines file with [track_report.py](../tools/track_report.py).

| Run parameter | Value |
| --- | --- |
| Source | 1920 × 1080, 60 frames/s, 8 seconds |
| Detector | YOLO11n on CPU, inference size 640, confidence threshold 0.40 |
| Classes | COCO car, motorcycle, bus and truck |
| Association | ByteTrack with persistent state for one video |
| Observed counts | Minimum 8, median 13, maximum 16 active tracks |
| Selected ID | 06 in all 480 frames, chosen retrospectively for review |

A track is active when a returned box has an assigned ID in that frame. Two cars can occlude each other, one vehicle can acquire several IDs, and a tracker can switch identities. There are no independent labels for this clip. No vehicle count across the full recording, identity accuracy, precision, recall or real-time inference speed is inferred.

**Why disable lane and distance readouts?** In a diagnostic pass the forward-facing lane fitter returned a line pair on 416 frames. The road edges can span two traffic lanes and the camera has no ego vehicle. A computed center would be misleading. The roadside mode bypasses lane fitting, rejects calibration arguments and leaves `in_lane`, `estimate_m`, `nearest_car_m` and `offset_fraction` empty. The calibration snapshot in this repository has no confirmed relationship to this recording.

**How to read the display.** White brackets indicate additional tracks. Green, amber and blue distinguish three slots. A pinned ID owns the green slot. Other slots favor large visible boxes and retain an ID briefly through missed observations. Missing tracks have no box or score on that frame. The plot shows up to four seconds of active ID counts. Scores average detections for each ID over the latest half second or the shorter available history. They are detector confidence values. The overlay softens possible plate regions after inference. This heuristic can miss identifying details.

**How to read the CSV.** `frame` is zero-based, while the video label starts at F 0001. `active_tracks` counts IDs currently visible. `present` marks whether the selected ID is present. The columns `x1_px` through `y2_px` give the track box in source pixels from the top-left corner. `confidence` is the observation score before display averaging. An absent track has empty coordinate and confidence fields.

## Reading the synthetic sequence

The [scene generator](../adas/demo.py) projects a 3.6 m lane and two 1.8 m cars onto an ideal pinhole camera with a 750 px focal length. The scene supplies the boxes and IDs. Lane extraction runs on the raw pixels before drawing any overlay. The car at the right stays at 12.5 m throughout.

| Frame | In-lane car | Expected interpretation |
| ---: | ---: | --- |
| 0 | 24.5 m | Ignore the closer car in the adjacent lane |
| 36 | 15.5 m | Camera shifted right relative to lane center |
| 72 | 6.5 m | The in-lane car enters the closest band |
| 108 | 15.5 m | Camera shifted left relative to lane center |

The simulator and estimator share the same width assumption. Agreement verifies arithmetic and target selection for this scene. It cannot establish real-world distance accuracy or detector performance.

## Detector and tracker

Install the optional dependencies and provide a local YOLO11n checkpoint. The check uses the bus sample distributed with the tested Ultralytics package. Its temporary clip is removed when the check finishes.

```bash
python -m pip install -r requirements-yolo.txt
python -m tools.check_detector yolo11n.pt
```

The separate CPU check used Ultralytics 8.3.253, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, lap 0.5.14 and a headless OpenCV 5.1.0.95 build. A repeated image exercises decoding, inference, tracker persistence and serialization. Evaluating tracking through motion or occlusion requires labeled sequences.

## Geometry and output conventions

The camera model estimates optical-axis depth from a car box of width $w$ pixels, an assumed car width $W$ metres and focal length $f_x$ pixels.

$$
Z \approx \frac{f_x W}{w}
$$

The default $W$ is 1.80 m. At a fixed box width, a 10% change in this assumption changes the estimate by 10%. Yaw, occlusion, different vehicle shapes, lens errors and loose boxes can add bias. The code rejects horizontally clipped boxes and other vehicle classes for this calculation.

At 90% of the image height, the signed lane offset is

$$
e = \frac{x_{\mathrm{image\ center}} - (x_L+x_R)/2}{x_R-x_L}
$$

Positive values indicate that the camera center is to the right of the fitted lane center. The default offset band is ±0.15 of the fitted lane width. Straight-line fitting assumes visible lane markings and a roughly centered forward view. Curves, shadows and missing markings can produce wrong or unavailable fits.

A car is eligible when its bottom midpoint lies between the fitted boundaries in the lower region of the image and its depth is available. The nearest eligible car determines the display. The 8 m and 15 m cutoffs reproduce the original experiment. They do not account for speed, time gap or stopping distance.

| Field in `frames.jsonl` | Meaning |
| --- | --- |
| `frame`, `time_s` | Zero-based frame index and nominal time based on video FPS. Image time is null. |
| `boxes_source` | `fixture`, `yolo` or `none` |
| `lane_lines` | Left and right line coefficients for normalized coordinates $x = ay + b$ |
| `offset_fraction`, `lane_state` | Signed fraction and offset band. A missing fit gives `null` and `UNAVAILABLE`. |
| `vehicles` | Class, box in pixels, optional track ID, detector confidence, lane membership and approximate depth |
| `nearest_car_m`, `proximity` | Selected depth and a band of ≤8 m, >8 to ≤15 m, or >15 m. Missing evidence gives `null` and `UNAVAILABLE`. |

## From separate exercises to one pipeline

The 20 [archived Python files](../experiments/) include the menu plus five groups of exercises. The old coordinate example uses a 9 × 6 grid. The final calibration script uses 7 × 6 inner corners and a unit square. The new command exposes both grid size and physical spacing. A 30 mm default comes from the coordinate example. The reference file itself does not record board dimensions.

The original scripts expect particular working directories, filenames and GUI windows. Run a copy of `experiments/main.py` with its working directory set to `experiments/` if reproducing those exercises. Supply the expected images, videos and weights first. Some original scripts write to fixed result paths including the calibration file. The integrated application writes to fresh output locations.

The next useful validation would pair a short, authorized recording from the calibrated camera with independent distance measurements and lane labels. Report missing estimates separately from distance errors, and count cases where the wrong lane supplies the selected car.
