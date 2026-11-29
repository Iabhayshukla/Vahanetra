#!/usr/bin/env python3
"""Evaluate YOLO mAP and per-class metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO model.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=Path("ml/evaluation/results"))
    parser.add_argument("--name", default="map")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        print(f"Error: model not found: {args.model}", file=sys.stderr)
        return 2
    if not args.data.is_file():
        print(f"Error: dataset YAML not found: {args.data}", file=sys.stderr)
        return 2
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: install dependencies with `pip install -r ml/requirements.txt`", file=sys.stderr)
        return 3

    args.project.mkdir(parents=True, exist_ok=True)
    metrics = YOLO(str(args.model)).val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
    )
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("Per-class AP:")
    for class_id, name in metrics.names.items():
        ap50 = metrics.box.ap50_per_class[class_id]
        print(f"{name}: AP50={ap50:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())