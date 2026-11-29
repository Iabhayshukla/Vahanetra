#!/usr/bin/env python3
"""Train and validate a YOLO license-plate detector."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO license-plate detection model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("ml/datasets/plates/data.yaml"),
        help="YOLO dataset YAML (default: ml/datasets/plates/data.yaml)",
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("ml/runs"),
        help="Directory for training outputs",
    )
    parser.add_argument("--name", default="plates")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and dataset without importing or training",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be at least 32")
    if args.batch < 1:
        raise ValueError("--batch must be at least 1")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative")

    if not args.dry_run and not args.data.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {args.data}\n"
            "Create it in YOLO format or pass --data <path>."
        )


def main() -> int:
    args = parse_args()

    try:
        validate_args(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print("Configuration valid")
        print(f"Dataset: {args.data}")
        print(f"Model: {args.model}")
        print(f"Epochs: {args.epochs}")
        print(f"Image size: {args.imgsz}")
        print(f"Batch: {args.batch}")
        print(f"Device: {args.device}")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            "Error: Ultralytics is not installed. "
            "Install it with `pip install ultralytics`.",
            file=sys.stderr,
        )
        return 3

    args.project.mkdir(parents=True, exist_ok=True)
    project = str(args.project.resolve())
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=project,
        name=args.name,
    )
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=project,
        name=f"{args.name}_validation",
    )

    print(f"Training complete: {args.project / args.name}")
    print(f"Validation metrics: {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())