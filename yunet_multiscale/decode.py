"""Decoding of raw YuNet heads into faces.

YuNet (Wu, Peng, Yu; OpenCV Zoo, MIT) emits, per stride s in {8, 16, 32}, a classification,
objectness, box and five-landmark head over a (H/s) x (W/s) anchor grid. This module turns
one pass of those heads into source-normalized boxes, landmarks and scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STRIDES = (8, 16, 32)
HEADS = ("cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32",
         "bbox_8", "bbox_16", "bbox_32", "kps_8", "kps_16", "kps_32")


@dataclass
class Letterbox:
    """Top-left letterbox of a source image into a model input box: box_px = source_px * scale."""

    scale: float
    source_width: int
    source_height: int


@dataclass
class Faces:
    """Faces in source-normalized coordinates (0..1).

    boxes: (N, 4) x1, y1, x2, y2 · landmarks: (N, 10) right eye, left eye, nose, right and
    left mouth corner as (x, y) · scores: (N,)
    """

    boxes: np.ndarray
    landmarks: np.ndarray
    scores: np.ndarray

    @staticmethod
    def empty() -> "Faces":
        return Faces(np.zeros((0, 4), np.float32), np.zeros((0, 10), np.float32),
                     np.zeros((0,), np.float32))

    def __len__(self) -> int:
        return len(self.scores)

    def take(self, index) -> "Faces":
        return Faces(self.boxes[index], self.landmarks[index], self.scores[index])

    @staticmethod
    def concat(parts: list["Faces"]) -> "Faces":
        if not parts:
            return Faces.empty()
        return Faces(np.concatenate([p.boxes for p in parts]),
                     np.concatenate([p.landmarks for p in parts]),
                     np.concatenate([p.scores for p in parts]))


def decode_yunet(outputs: list[np.ndarray], input_size: tuple[int, int], letterbox: Letterbox,
                 score_threshold: float, mirror_width: float | None = None) -> Faces:
    """Raw candidates of one YuNet pass at or above `score_threshold`, before suppression.

    `outputs` are the twelve heads in HEADS order, `input_size` the (width, height) of the pass.
    The score is sqrt(cls * obj); boxes are centre offsets plus log sizes in stride units,
    landmarks are offsets from the cell. `mirror_width` unmirrors a pass over a horizontally
    flipped input box of that width, in box space before the letterbox mapping.
    """
    if len(outputs) != len(HEADS):
        raise ValueError("YuNet requires twelve outputs")
    width, height = input_size
    to_x = letterbox.scale * letterbox.source_width
    to_y = letterbox.scale * letterbox.source_height
    unmirror = (lambda x: x) if mirror_width is None else (lambda x: mirror_width - x)
    parts = []
    for level, stride in enumerate(STRIDES):
        columns = width // stride
        cells = columns * (height // stride)
        classes = outputs[level].reshape(-1)
        objects = outputs[level + 3].reshape(-1)
        boxes = outputs[level + 6].reshape(-1, 4)
        landmarks = outputs[level + 9].reshape(-1, 10)
        if len(classes) != cells or len(objects) != cells or len(boxes) != cells \
                or len(landmarks) != cells:
            raise ValueError(f"invalid YuNet stride-{stride} output length")
        score = np.sqrt(np.clip(classes, 0, 1) * np.clip(objects, 0, 1))
        keep = np.flatnonzero(np.isfinite(score) & (score >= score_threshold))
        if keep.size == 0:
            continue
        grid_x = (keep % columns).astype(np.float32)
        grid_y = (keep // columns).astype(np.float32)
        box = boxes[keep]
        centre_x = (grid_x + box[:, 0]) * stride
        centre_y = (grid_y + box[:, 1]) * stride
        half_w = np.exp(np.minimum(box[:, 2], 10.0)) * stride * 0.5
        half_h = np.exp(np.minimum(box[:, 3], 10.0)) * stride * 0.5
        left, right = unmirror(centre_x - half_w), unmirror(centre_x + half_w)
        x1 = np.clip(np.minimum(left, right) / to_x, 0, 1)
        x2 = np.clip(np.maximum(left, right) / to_x, 0, 1)
        y1 = np.clip((centre_y - half_h) / to_y, 0, 1)
        y2 = np.clip((centre_y + half_h) / to_y, 0, 1)
        points = landmarks[keep].reshape(-1, 5, 2)
        px = np.clip(unmirror((grid_x[:, None] + points[..., 0]) * stride) / to_x, 0, 1)
        py = np.clip(((grid_y[:, None] + points[..., 1]) * stride) / to_y, 0, 1)
        valid = (x2 > x1) & (y2 > y1)
        parts.append(Faces(np.stack([x1, y1, x2, y2], 1)[valid],
                           np.stack([px, py], 2).reshape(-1, 10)[valid],
                           score[keep][valid]))
    return Faces.concat(parts)
