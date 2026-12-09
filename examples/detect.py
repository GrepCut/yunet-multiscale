#!/usr/bin/env python3
"""Detect faces in an image and draw them.

  python examples/detect.py photo.jpg                 # writes photo_faces.jpg
  python examples/detect.py photo.jpg --threshold 0.7 --out result.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from yunet_multiscale import DEFAULT_THRESHOLD, YuNetMultiscale  # noqa: E402

COLORS = ((255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("image", type=Path)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="calibrated score threshold (default 0.5)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        sys.exit(f"cannot read {args.image}")
    faces = YuNetMultiscale().detect(image, score_threshold=args.threshold)
    for face in faces:
        x, y, w, h = face[:4].round().astype(int)
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for i, color in enumerate(COLORS):
            cv2.circle(image, (round(face[4 + 2 * i]), round(face[5 + 2 * i])), 2, color, -1)
        cv2.putText(image, f"{face[14]:.2f}", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    out = args.out or args.image.with_name(f"{args.image.stem}_faces.jpg")
    cv2.imwrite(str(out), image)
    print(f"{len(faces)} faces -> {out}")


if __name__ == "__main__":
    main()
