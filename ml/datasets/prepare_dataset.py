#!/usr/bin/env python3
"""Prepare a YOLO dataset by pairing images with labels and splitting it."""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split paired YOLO images and labels into train/val/test folders."
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/datasets/prepared"))
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_items(items: list[Path], train: float, val: float, seed: int) -> dict[str, list[Path]]:
    random.Random(seed).shuffle(items)
    train_end = int(len(items) * train)
    val_end = train_end + int(len(items) * val)
    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }


def main() -> int:
    args = parse_args()
    ratios = (args.train, args.val, args.test)

    if any(ratio < 0 for ratio in ratios) or abs(sum(ratios) - 1.0) > 0.0001:
        print("Error: --train, --val, and --test must be non-negative and sum to 1.", file=sys.stderr)
        return 2
    if not args.images.is_dir():
        print(f"Error: image directory not found: {args.images}", file=sys.stderr)
        return 2
    if not args.labels.is_dir():
        print(f"Error: label directory not found: {args.labels}", file=sys.stderr)
        return 2

    paired: list[tuple[Path, Path]] = []
    for image in args.images.rglob("*"):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = args.labels / f"{image.stem}.txt"
        if label.is_file():
            paired.append((image, label))

    if not paired:
        print(
            "Error: no image/label pairs found. Labels must be TXT files with the same stem.",
            file=sys.stderr,
        )
        return 2

    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    images = [image for image, _ in paired]
    split_images = split_items(images, args.train, args.val, args.seed)
    image_to_label = {image: label for image, label in paired}

    for split, split_paths in split_images.items():
        for image in split_paths:
            shutil.copy2(image, args.output / "images" / split / image.name)
            shutil.copy2(
                image_to_label[image],
                args.output / "labels" / split / f"{image.stem}.txt",
            )

    print(f"Prepared {len(paired)} paired samples in {args.output}")
    for split, split_paths in split_images.items():
        print(f"{split}: {len(split_paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())