#!/usr/bin/env python3
"""
Quick CLI inference test — no server needed.
Usage:
    python scripts/test_inference.py --image path/to/image.jpg --technique dl
    python scripts/test_inference.py --image path/to/image.jpg --technique cv
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_dl(image_bytes: bytes):
    from app.detectors.dl_detector import DLDetector
    d = DLDetector()
    print("Loading DL model (this may take ~30s on first run)...")
    d.load()
    result = d.predict(image_bytes)
    return result


def test_cv(image_bytes: bytes):
    from app.detectors.cv_detector import CVDetector
    d = CVDetector()
    result = d.predict(image_bytes)
    return result


def main():
    parser = argparse.ArgumentParser(description="Test image detection offline.")
    parser.add_argument("--image", required=True, help="Path to image file")
    parser.add_argument(
        "--technique",
        choices=["dl", "cv"],
        default="dl",
        help="Detection technique to use",
    )
    args = parser.parse_args()

    path = Path(args.image)
    if not path.exists():
        print(f"Error: file not found: {path}")
        sys.exit(1)

    image_bytes = path.read_bytes()
    print(f"Image: {path.name}  ({len(image_bytes) / 1024:.1f} KB)\n")

    if args.technique == "dl":
        result = test_dl(image_bytes)
    else:
        result = test_cv(image_bytes)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
