# DIP_Project

Digital Image Processing lecture project for parking lot occupancy detection.

## Project Approaches

This repository now contains two complementary approaches:

1. `ParkingSpacePicker.py`: the original classical image processing workflow. Parking spaces are selected manually and saved into `CarParkPos`.
2. `yolo_parking_counter.py`: a YOLO-based workflow that detects vehicles automatically from an image, video, webcam, or stream and estimates parking occupancy from a known total capacity.

The YOLO workflow removes the manual parking-space selection step, but it still needs a known parking capacity to calculate an occupancy percentage. It counts detected vehicles, not individual marked parking slots.

## Setup

Use Google Colab or a Python 3.10/3.11 environment. The YOLO stack depends on PyTorch, and very new Python versions may not have compatible wheels yet.

```bash
pip install -r requirements.txt
```

Detailed Turkish setup and run guide: [KURULUM_VE_CALISTIRMA_REHBERI.md](KURULUM_VE_CALISTIRMA_REHBERI.md)

## YOLO Parking Counter

Quick Makefile commands:

```bash
make detect-slots
make import-legacy
make edit-slots
make run-hybrid
```

For a short test:

```bash
make run-hybrid-short MAX_FRAMES=80
```

The default `make run-hybrid` command uses a faster CPU demo profile: it processes every 30th frame and resizes output to 640px width. For smoother output:

Default output names include the processing profile, for example `output_yolo_parking_step30_640w.mp4`.

```bash
make run-hybrid FRAME_STEP=10
```

For full-quality processing:

```bash
make run-hybrid FRAME_STEP=1 RESIZE_WIDTH=
```

If CUDA is available:

```bash
make run-hybrid DEVICE=0
```

Run on one of the included test images:

```bash
python yolo_parking_counter.py --source parking_lot_mixed.jpg --capacity 43 --output output_yolo_parking.jpg
```

Run on a video file:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --capacity 43 --output output_yolo_parking.mp4
```

Run on a video file with moving/parked classification and observed parking-slot learning:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --learn-slots --output output_yolo_parking.mp4 --metrics-csv parking_metrics.csv
```

Generate parking slot candidates from the first frame with OpenCV:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --detect-slots-opencv --slots-json parking_slots.json
```

Manually add or fix slots on the first frame with the one-click rectangle editor:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --edit-slots --editor-mode rect --slots-json parking_slots.json --slot-width 15 --slot-height 20
```

Import old `ParkingSpacePicker.py` / `CarParkPos` rectangle slots into JSON:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --slots-json parking_slots.json --import-carparkpos CarParkPos --slot-width 15 --slot-height 20
```

Run hybrid analysis with YOLO tracking plus polygon slots:

```bash
python yolo_parking_counter.py --source path/to/parking_video.mp4 --learn-slots --slots-json parking_slots.json --output output_yolo_parking.mp4 --metrics-csv parking_metrics.csv
```

Run on a webcam:

```bash
python yolo_parking_counter.py --source 0 --capacity 43 --show
```

Useful options:

- `--model yolo11n.pt`: pretrained YOLO model checkpoint. If needed, `yolov8n.pt` can also be used.
- `--device 0`: choose an Ultralytics device such as `cpu`, `0`, or `cuda:0`.
- `--confidence 0.35`: minimum confidence for vehicle detections.
- `--capacity 43`: total known parking capacity.
- `--show`: display the annotated output while processing.
- `--learn-slots`: use YOLO tracking to separate moving vehicles from parked vehicles and learn observed parking slots over time.
- `--stationary-seconds 5`: minimum stationary time before a tracked vehicle is treated as parked.
- `--movement-threshold 0.03`: normalized movement threshold for parked classification. Increase it if parked cars are sometimes counted as moving.
- `--slot-match-distance 90`: pixel distance threshold that syncs small manual/legacy slot anchors with parked YOLO vehicles.
- `--metrics-csv parking_metrics.csv`: save frame-level moving/parked/occupancy metrics.
- `--slots-json parking_slots.json`: load/save 4-point polygon parking slots.
- `--detect-slots-opencv`: create first-frame OpenCV slot candidates from parking lines.
- `--edit-slots`: open the GUI editor. In the default rect mode, left click adds a fixed slot, right click deletes a slot, `Ctrl+Z`/`z`/`u` undo, `s` saves, `q` quits. Toolbar buttons provide Undo, Save, Clear, and Quit.
- `--editor-mode rect`: old picker-style one-click fixed rectangle slots. This is the recommended manual workflow.
- `--import-carparkpos CarParkPos`: convert legacy pickle coordinates into JSON polygon slots.
- `--slot-width 15 --slot-height 20`: rectangle size for legacy import and rect editor mode.
- `--max-frames 200`: process only the first N frames for quick tests.
- `--frame-step 30`: process every Nth frame for faster video output.
- `--resize-width 640`: resize frames before inference/output for speed.
- `--progress-every 5`: print progress and ETA every N processed frames.

## Output

The script draws vehicle bounding boxes and a live summary panel:

- detected vehicle count
- total capacity
- estimated empty spaces
- estimated occupancy percentage

With `--learn-slots`, the script draws moving vehicles, parked vehicles, and learned observed slots separately. With `--slots-json`, the reported capacity comes from polygon slots loaded from JSON plus any new observed slots. This lets the project include parking spaces that stay empty for the entire video.

For final reporting, the classical method can be presented as a fixed-camera/manual-slot baseline, while the YOLO method can be presented as the dynamic video-oriented version.
