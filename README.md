# Simple Body Tracker

A native macOS app (Swift + SwiftUI) for real-time body tracking from a webcam with
[Ultralytics YOLO pose models](https://docs.ultralytics.com/tasks/pose/). It draws each person's bounding
box, 17-point COCO skeleton and keypoints on top of the live video.

- **Latest model support:** YOLO26-pose (Ultralytics' latest release, NMS-free) in all sizes (n/s/m/l/x),
  plus YOLO11-pose. The catalog is refreshed from Ultralytics' GitHub releases at launch, so newer
  generations show up automatically once they're published.
- **Model management:** download, convert, import, select and delete models in the app.
- **Camera selection:** any camera macOS exposes (built-in, USB, Continuity Camera, Desk View), with a
  resolution picker that defaults to 1920×1080 and falls back to the closest available resolution.
- **Core ML inference** on the Neural Engine / GPU / CPU (selectable).

## Requirements

| | |
|---|---|
| macOS | 15 Sequoia or later (Apple Silicon recommended; Intel works) |
| Build tools | Xcode 16 or later (Swift 6 toolchain). Command Line Tools alone usually suffice. |
| Model conversion | Python 3.10–3.13 **or** [`uv`](https://docs.astral.sh/uv/). For example `brew install python@3.12` or `brew install uv`. |

Python is only used to convert Ultralytics' PyTorch checkpoints (`.pt`) to Core ML. The app creates its
own private virtual environment with `ultralytics`, `coremltools` and PyTorch the first time it converts a
model. That's about 1 GB and takes a few minutes. You don't need to install anything with pip yourself.

## Build and run

```bash
git clone https://github.com/spatial-workshops/simple-body-tracker.git
```

```bash
cd simple-body-tracker
```

Build `build/SimpleBodyTracker.app`:

```bash
scripts/build.sh
```

Build and launch:

```bash
scripts/run.sh
```

Script options:

| Command | What it does |
|---|---|
| `scripts/build.sh --debug` | Debug build |
| `scripts/build.sh --clean` | Delete `.build/` and `build/` first |
| `scripts/build.sh --universal` | Universal (arm64 + x86_64) binary (needs full Xcode) |
| `CODESIGN_IDENTITY="Developer ID Application: …" scripts/build.sh` | Sign with a real identity and the hardened runtime. The default is ad-hoc signing. |
| `scripts/run.sh --no-build` | Launch the existing build |
| `scripts/run.sh --logs` | Launch, then stream the app's log messages in the terminal |

You can also copy `build/SimpleBodyTracker.app` into `/Applications`.

> **Camera permission.** macOS asks for camera access on first launch. If you denied it, enable it in
> System Settings › Privacy & Security › Camera. The app is ad-hoc signed, so macOS may ask again after a
> rebuild. Always launch through `scripts/run.sh` or `open`. Running the bare executable (for example
> with `swift run`) skips the app bundle's `Info.plist`, so camera access fails.

## First run

1. Launch the app and allow camera access.
2. Click **Manage Models…** in the sidebar, or the button over the video.
3. Click **Download** next to **YOLO26n-pose** (fastest) or a larger size. The app:
   1. downloads the `.pt` checkpoint from `github.com/ultralytics/assets`;
   2. creates its Python environment, the first time only;
   3. exports the checkpoint to Core ML (`.mlpackage`, 640×640 input) and compiles it.
4. The model is selected automatically when it finishes, and tracking starts.

In the sidebar you can switch camera, resolution, model and compute units. You can also adjust the person
and keypoint confidence thresholds, mirror the video, and toggle boxes, skeleton, keypoints and labels.

### Model Manager

- **Download / Reinstall / Use / Delete** models from the Ultralytics catalog. Models are grouped by
  generation, and the newest generation is marked *LATEST*.
- **Refresh** (↻) checks GitHub for newly published pose checkpoints.
- **Import…** adds a local `.pt` checkpoint, such as one you trained yourself, which gets converted. It also
  accepts an existing Core ML model (`.mlpackage`, `.mlmodel`, `.mlmodelc`).
- **Add from URL…** downloads and converts a `.pt` checkpoint from any direct link.
- **Python interpreter** (footer): optionally point to a specific `python3.x`. **Reset Python Environment**
  rebuilds the private environment.
- Each job has an expandable log of the download, pip and export output, for troubleshooting.

### Converting models from the command line (optional)

`scripts/export_models.sh` runs the same conversion outside the app, using the same Python environment:

```bash
scripts/export_models.sh --install yolo26n-pose yolo26s-pose
```

```bash
scripts/export_models.sh ~/Downloads/my-custom-pose.pt
```

With `--install`, models go straight into the app's library and appear when the Model Manager opens.
Without it, `.mlpackage` files are written to `./models/` for you to import. Set
`PYTHON=/path/to/python3.12` to choose the interpreter.

## Where things are stored

`~/Library/Application Support/SimpleBodyTracker/`

| Path | Contents |
|---|---|
| `Models/<id>/` | `model.mlpackage`, compiled `model.mlmodelc`, `info.json` |
| `Downloads/` | Cached `.pt` checkpoints |
| `Python/venv/` | Private Python environment used for conversion |
| `catalog.json` | Last fetched model catalog |

To reset everything, quit the app and delete that folder.

## How it works

```
AVCaptureSession (BGRA frames, chosen camera/format)
  ├─ AVCaptureVideoPreviewLayer ─────────────── live video (aspect-fit)
  └─ AVCaptureVideoDataOutput (late frames dropped)
        └─ InferenceProcessor ─ PoseEstimator
              letterbox → 640×640 (Core Image, gray padding)
              MLModel.prediction (Core ML: ANE/GPU/CPU)
              decode → [boxes, scores, 17 keypoints] (+ NMS for YOLO11)
              map back to normalized frame coordinates
        └─ SwiftUI Canvas overlay (boxes, skeleton, keypoints, labels)
```

The decoder supports both output layouts Ultralytics produces:

| Model | Export | Core ML output | Post-processing |
|---|---|---|---|
| YOLO26-pose | `nms=False` (end-to-end head) | `[1, 300, 57]`: `x1 y1 x2 y2 score class` + 17×(x, y, conf) | threshold only |
| YOLO11 / YOLOv8-pose | default | `[1, 56, 8400]`: `cx cy w h score` + 17×(x, y, conf) | threshold + NMS (IoU 0.7) |

### Source layout

```
Package.swift                         SwiftPM package (macOS 15+, executable target)
Resources/Info.plist                  App bundle Info.plist (camera usage description)
Resources/SimpleBodyTracker.entitlements
scripts/build.sh                      Build + bundle + codesign build/SimpleBodyTracker.app
scripts/run.sh                        Build and launch
scripts/export_model.py               .pt → .mlpackage exporter (bundled into the app)
scripts/export_models.sh              CLI conversion / install
Sources/SimpleBodyTracker/
  App/        SimpleBodyTrackerApp, AppModel (state + wiring), AppPaths
  Camera/     CameraManager (discovery, resolution selection, capture session)
  Inference/  PoseEstimator (Core ML + decode), InferenceProcessor, PoseTypes (COCO skeleton)
  Models/     ModelStore, ModelSpec catalog, PythonEnvironment, FileDownloader, ProcessRunner
  Views/      ContentView, SidebarView, TrackerView, CameraPreview, PoseOverlayView, ModelManagerView
```

To work on the code in Xcode, run `open Package.swift`. Build and launch through `scripts/run.sh` so the
app runs as a proper bundle with camera permission.

## Troubleshooting

- **"No compatible Python … was found"**: install Python 3.12 (`brew install python@3.12`) or `uv`
  (`brew install uv`), or enter an interpreter path in the Model Manager footer.
- **Conversion fails**: expand the job's **Log** in the Model Manager. Click **Reset Python Environment**
  and try again, or run `scripts/export_models.sh yolo26n-pose` in a terminal to see the full output.
- **Black video or no cameras listed**: check camera permission in System Settings, and that no other app
  is using the camera exclusively.
- **Low frame rate**: use a smaller model (n or s), keep **Compute** on *All*, or pick a lower camera
  resolution. Resolution affects capture and pre-processing cost only. The model always runs at 640×640.

## License note

Ultralytics YOLO models and the `ultralytics` package are licensed under
[AGPL-3.0](https://ultralytics.com/license), with commercial licenses available from Ultralytics. Check that
your use of the downloaded models complies.
