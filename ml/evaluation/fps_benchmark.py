#!/usr/bin/env python3
"""Measure YOLO inference throughput and latency."""

from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a YOLO model.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model.is_file():
        print(f"Error: model not found: {args.model}", file=sys.stderr)
        return 2
    if not args.images.exists():
        print(f"Error: image path not found: {args.images}", file=sys.stderr)
        return 2
    if args.iterations < 1 or args.warmup < 0:
        print("Error: iterations must be positive and warmup cannot be negative.", file=sys.stderr)
        return 2
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: install dependencies with `pip install -r ml/requirements.txt`", file=sys.stderr)
        return 3

    model = YOLO(str(args.model))
    for _ in range(args.warmup):
        model.predict(source=str(args.images), imgsz=args.imgsz, device=args.device, verbose=False)

    start = time.perf_counter()
    for _ in range(args.iterations):
        model.predict(source=str(args.images), imgsz=args.imgsz, device=args.device, verbose=False)
    elapsed = time.perf_counter() - start

    print(f"Iterations: {args.iterations}")
    print(f"Average latency: {(elapsed / args.iterations) * 1000:.2f} ms")
    print(f"Throughput: {args.iterations / elapsed:.2f} FPS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())