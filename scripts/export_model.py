#!/usr/bin/env python3
"""Export an Ultralytics YOLO pose checkpoint (.pt) to a Core ML package for Simple Body Tracker.

Used by the app (bundled into SimpleBodyTracker.app/Contents/Resources) and by
scripts/export_models.sh. Requires: ultralytics>=8.4.0, coremltools>=9.0.

Output tensor layouts understood by the app:
  * NMS-free / end-to-end heads (YOLO26+): exported with nms=False -> [1, 300, 6 + K*3]
  * Classic heads (YOLO11, YOLOv8):        raw output             -> [1, 5 + K*3, anchors]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", help="Path to a .pt checkpoint, or an Ultralytics model name such as yolo26n-pose.pt")
    parser.add_argument("--output", required=True, help="Destination .mlpackage path")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size (default: 640)")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    if model.task != "pose":
        print(f"error: {args.weights} is a '{model.task}' model, not a pose model", file=sys.stderr)
        return 2

    head = model.model.model[-1]
    # NMS-free heads keep a separate one-to-one branch; export that branch so no NMS is needed.
    end_to_end = getattr(head, "one2one_cv2", None) is not None
    export_args = {"format": "coreml", "imgsz": args.imgsz}
    if end_to_end:
        export_args["nms"] = False

    print(f"Exporting {args.weights} (head={type(head).__name__}, end2end={end_to_end}) with {export_args}", flush=True)
    exported = Path(model.export(**export_args))

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        shutil.rmtree(output) if output.is_dir() else output.unlink()
    shutil.move(str(exported), str(output))

    summary = {
        "output": str(output),
        "task": model.task,
        "end2end": end_to_end,
        "imgsz": args.imgsz,
        "kpt_shape": list(getattr(head, "kpt_shape", [17, 3])),
    }
    print("RESULT " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
