# Monocular ADAS · Lane and vehicle perception

**Ismail Hilali**  ·  Electrical Engineering, Embedded Systems & Industrial Computing  ·  FST Béni Mellal

Can a tracker follow one car through dense motorway traffic? In this eight-second recording, **follow the silver car marked ID 06 in green**. It starts behind a dark car in the right-hand lane and moves toward the bottom of the frame.

![YOLO11n and ByteTrack dashboard with the moving car assigned ID 06 in green](docs/roadside.gif)

| Recorded input | Active tracks per frame | Median | Frames containing ID 06 |
| --- | ---: | ---: | ---: |
| 1920 × 1080 · 60 fps · 8 s | 8–16 | 13 | 480 / 480 |

The table describes one offline run. ID 06 was selected after inspecting the results. Its presence in every frame does not establish tracking accuracy. The preview plays at 8 fps. The [frame log](docs/roadside.csv) retains all 480 observations.

[Run the synthetic demo](#run-the-demo) · [Track a recording](#fixed-camera) · [Review the evidence](docs/validation.md) · [Original experiments](experiments/)

## Two camera viewpoints

A roadside camera watches multiple lanes. A camera facing forward from a car can also support lane-relative measurements. The program keeps these two uses separate.

| View | Processing | Output |
| --- | --- | --- |
| [Fixed camera](adas/roadside.py) | YOLO11n vehicle detection and ByteTrack association | Track IDs, current count, recent counts and rolling detector scores |
| [Forward camera](adas/vision.py) | Lane fitting and optional vehicle tracking, with lens correction when calibrated | Signed lane offset and approximate depth of the nearest eligible car |

The project explores perception for lane departure warning and adaptive cruise control. It runs on recorded media and has no vehicle control interface.

## Run the demo

Use Python 3.12 and open a terminal at the repository root. The demo needs NumPy and OpenCV. It runs locally without a dataset, GPU or model download.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py demo
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py demo
```

Open `outputs/demo/annotated.mp4` to play the eight-second sequence. Each line of `outputs/demo/frames.jsonl` describes one frame. Repeating a run creates a numbered folder so earlier results stay intact.

<details>
<summary>See the synthetic lane-selection test</summary>

![Rendered two-lane scene showing a fitted lane and simulated car boxes](docs/demo.gif)

The car on the right starts closer at 12.5 m. The algorithm selects the car in the fitted lane at 24.5 m. OpenCV estimates the lane boundaries from pixels. The simulator provides the boxes, IDs and camera model.

</details>

## How the forward camera pipeline works

```mermaid
flowchart TB
    A[Recorded frame] --> B[Optional lens correction]
    B --> C[Canny edges and Hough segments]
    B --> D[YOLO11n vehicle boxes]
    C --> E[Left and right lane boundaries]
    D --> F[ByteTrack IDs for video]
    E --> G[Lane offset and car selection]
    F --> G
    H[Scaled focal length and assumed car width] --> G
    G --> I[Annotated media and JSON Lines]
```

| Stage | Implementation | Output |
| --- | --- | --- |
| Camera calibration | [OpenCV checkerboard calibration](adas/camera.py) | Intrinsics, distortion, image size and reprojection errors |
| Vehicle perception | [YOLO11n and ByteTrack](adas/vision.py) | Cars, motorcycles, buses and trucks, with IDs on video |
| Lane estimation | [Canny and probabilistic Hough transform](adas/vision.py) | Two straight boundaries and signed offset as a fraction of lane width |
| In-lane selection | [Bounding box geometry](adas/vision.py) | Nearest eligible car, or an unavailable state when evidence is missing |
| Review | [Frame processing](adas/pipeline.py) and [overlay](adas/render.py) | An image or silent video with a synchronized data log |

## Use a recording

For the remaining commands, select the virtual environment in your terminal or substitute the Python path used above for `python`. Put local recordings under `data/`. Replace the example filenames with your own.

### Fixed camera

For a roadside MP4, install the optional dependencies and place your trusted local YOLO11n checkpoint in the project folder. The input video and model weights are excluded from this repository.

```bash
python -m pip install -r requirements-yolo.txt
python main.py analyze data/ADAS-Sample.mp4 --weights yolo11n.pt --view roadside --focus-id 6 --output outputs/roadside
python tools/track_report.py outputs/roadside/frames.jsonl --track 6 --output outputs/track.csv
```

Omit `--focus-id 6` on a new recording to let the dashboard select all three display slots. Track IDs belong to a single run. A pinned ID reserves one slot and appears only on frames where the tracker returns it. The display averages detector confidence over up to half a second. Read the [fixed-camera notes](docs/validation.md#fixed-camera-recording) for details.

### Forward camera

**1. Inspect lane markings.** The same command accepts a still image.

```bash
python main.py analyze data/road.mp4 --limit 120
```

**2. Add vehicle tracks.** Install the optional stack and supply a trusted local copy of `yolo11n.pt`. The detector uses the COCO vehicle classes. Model weights and personal recordings are excluded from this repository.

```bash
python -m pip install -r requirements-yolo.txt
python main.py analyze data/road.mp4 --weights yolo11n.pt --limit 120 --output outputs/tracks
```

**3. Enable approximate car distance.** Use images of a checkerboard from the same lens, zoom and recording mode. Count the internal corners and measure the square side. The example uses 7 × 6 corners with 30 mm squares. Adjust both parameters to match the board.

```bash
python main.py calibrate data/board --board 7x6 --square-mm 30 --output outputs/camera.npz
python main.py analyze data/road.mp4 --weights yolo11n.pt --calibration outputs/camera.npz --output outputs/range
```

A fresh calibration stores the native resolution. Analysis allows uniform resizing of the full frame and rejects aspect ratio changes. A crop with the same aspect ratio cannot be detected automatically. Use uncropped footage. Without a calibration, range values remain `null`.

### Make a small sample from a large video

Run `python tools/export_clip.py` to choose a local video with the file picker. The tool exports the first eight seconds to `outputs/ADAS-Sample.mp4` without sound or resizing. It keeps the original intact and sends nothing over the network. Review the clip for private details before sharing it. To select a later section without a file picker, run the following command.

```bash
python tools/export_clip.py data/road.mp4 --start 12 --seconds 8
```

## Calibration snapshot

`python main.py inspect` reads the [original calibration file](calibration/calibration_results.npz).

| Quantity | Stored value |
| --- | ---: |
| Focal lengths $f_x$, $f_y$ | 534.6480 px, 534.1978 px |
| Principal point $c_x$, $c_y$ | 336.0035 px, 238.2132 px |
| Mean reprojection error | 0.1607 px |
| RMS reprojection error | 0.1818 px |

These values describe the checkerboard fit. They do not measure vehicle distance accuracy. The archive omits the native resolution and source images. Reuse the file with `--calibration-size WIDTHxHEIGHT` only after independently confirming the calibration dimensions and camera match. The demo uses its own synthetic camera.

## Verify the results

```bash
python -m unittest discover -s tests -v
```

The [validation notes](docs/validation.md) cover the 28 tests, model check, geometry and limitations. The [original lab scripts](experiments/) preserve the progression from calibration to independent ACC and LDW experiments. The root [command-line application](main.py) combines the stages and records their outputs.

[Ismail Hilali on GitHub](https://github.com/ismailhilali9904-collab) · [LinkedIn](https://www.linkedin.com/in/ismail-hilali-b045a330a/)
