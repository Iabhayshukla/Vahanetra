#!/usr/bin/env python3
"""Export a trained YOLO model to OpenVINO format."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a YOLO model to OpenVINO.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/export/openvino"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--int8", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        print(f"Error: model not found: {args.model}", file=sys.stderr)
        return 2
    if args.half and args.int8:
        print("Error: --half and --int8 cannot be used together.", file=sys.stderr)
        return 2
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: install dependencies with `pip install -r ml/requirements.txt`", file=sys.stderr)
        return 3

    args.output.mkdir(parents=True, exist_ok=True)
    exported = YOLO(str(args.model)).export(
        format="openvino",
        imgsz=args.imgsz,
        half=args.half,
        int8=args.int8,
        project=str(args.output),
    )
    exported_path = Path(str(exported))
    destination = args.output / exported_path.name
    if exported_path.is_dir():
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(exported_path, destination)
    print(f"Exported model: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())