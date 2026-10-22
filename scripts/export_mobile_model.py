#!/usr/bin/env python3
"""
Export the selected POD detector model for Android.

Default target:
  mobile_app/android/app/src/main/assets/pod_yolo11n.onnx

The Android app uses ONNX Runtime Mobile, so this script exports a YOLO .pt
checkpoint to ONNX and copies it into the Android assets folder.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


DEFAULT_MODEL = Path("outputs/training-runs/yolo11n-colab-20260519/weights/best.pt")
DEFAULT_OUTPUT = Path("mobile_app/android/app/src/main/assets/pod_yolo11n.onnx")


def export_model(model_path: Path, output_path: Path, image_size: int) -> Path:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=image_size,
            simplify=True,
            dynamic=False,
            opset=12,
        )
    )

    shutil.copy2(exported, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export POD YOLO model to Android ONNX asset")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to YOLO .pt checkpoint",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination ONNX asset path",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Export image size",
    )
    args = parser.parse_args()

    output = export_model(args.model, args.output, args.imgsz)
    print(f"Android model exported to: {output}")


if __name__ == "__main__":
    main()
