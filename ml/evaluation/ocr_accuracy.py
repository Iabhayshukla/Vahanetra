#!/usr/bin/env python3
"""Evaluate OCR accuracy from image-ground-truth text pairs."""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalized(text: str) -> str:
    return "".join(character for character in text.upper() if character.isalnum())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure OCR character and exact-match accuracy.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.images.is_dir():
        print(f"Error: image directory not found: {args.images}", file=sys.stderr)
        return 2
    if not args.ground_truth.is_dir():
        print(f"Error: ground-truth directory not found: {args.ground_truth}", file=sys.stderr)
        return 2
    try:
        from edge.src.anpr.ocr import read_plate
    except (ImportError, AttributeError):
        print("Error: OCR implementation could not be imported.", file=sys.stderr)
        return 3

    exact = 0
    char_hits = 0
    char_total = 0
    count = 0
    for image in args.images.rglob("*"):
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        truth_file = args.ground_truth / f"{image.stem}.txt"
        if not truth_file.is_file():
            continue
        predicted = normalized(read_plate(str(image)))
        truth = normalized(truth_file.read_text(encoding="utf-8").strip())
        if predicted == truth:
            exact += 1
        matcher = difflib.SequenceMatcher(a=predicted, b=truth)
        char_hits += sum(block.size for block in matcher.get_matching_blocks())
        char_total += max(len(predicted), len(truth), 1)
        count += 1

    if count == 0:
        print("Error: no matching image/.txt ground-truth pairs found.", file=sys.stderr)
        return 2

    print(f"Samples: {count}")
    print(f"Exact-match accuracy: {(exact / count) * 100:.2f}%")
    print(f"Character accuracy: {(char_hits / char_total) * 100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())