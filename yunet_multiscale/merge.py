"""Per-view suppression, cross-view agreement fusion and score calibration."""

from __future__ import annotations

import numpy as np

from .decode import Faces

#: Per-view decoder floor. Low-confidence views still vote for agreement.
VIEW_FLOOR = 0.05
SUPPRESSION_IOU = 0.4
MEMBER_IOU = 0.5
AGREEMENT = 0.35

#: Fused score -> calibrated score knots. Each pair maps a fused threshold to the SCRFD-10G
#: threshold with the same precision on a WIDER FACE holdout, so 0.5 / 0.6 / 0.7 keep the
#: meaning they had for that detector. Fused scores below 0.745 map under 0.5.
SCORE_KNOTS = ((0.0, 0.0), (0.745, 0.5), (0.815, 0.6), (0.855, 0.7), (0.91, 0.8), (1.0, 1.0))


#: Above this many boxes the IoU matrix would be too large; suppression then goes row by row.
MATRIX_LIMIT = 4096


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, M) IoU of x1, y1, x2, y2 boxes."""
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def greedy_nms(faces: Faces) -> Faces:
    """Keeps the highest-scoring box of every group whose IoU with it exceeds 0.4.
    Coordinates and scores are not averaged."""
    order = np.argsort(-faces.scores, kind="stable")
    boxes = faces.boxes[order]
    count = len(order)
    suppress = iou_matrix(boxes, boxes) > SUPPRESSION_IOU if count <= MATRIX_LIMIT else None
    alive = np.ones(count, bool)
    kept = []
    for index in range(count):
        if alive[index]:
            kept.append(index)
            row = suppress[index] if suppress is not None else \
                iou_matrix(boxes[index:index + 1], boxes)[0] > SUPPRESSION_IOU
            alive &= ~row
    return faces.take(order[np.array(kept, dtype=np.int64)])


def merge_views(views: list[Faces]) -> Faces:
    """Fuses suppressed per-view detections.

    Each box joins the cluster whose leader it overlaps most (IoU > 0.4) or starts a new one;
    a cluster takes at most one member per view (IoU >= 0.5). Coordinates are the
    score^2-weighted member mean, landmarks are the leader's, and the score blends the
    leader with the best other view: 0.65 * leader + 0.35 * best_other. A face seen by a
    single view is therefore discounted to 0.65 of its score.
    """
    rows = Faces.concat(views)
    if not len(rows):
        return Faces.empty()
    view_of = np.concatenate([np.full(len(v), i) for i, v in enumerate(views)])
    order = np.argsort(-rows.scores, kind="stable")
    rows, view_of = rows.take(order), view_of[order].tolist()
    count = len(rows)
    overlaps = iou_matrix(rows.boxes, rows.boxes) if count <= MATRIX_LIMIT else None
    leaders: list[int] = []
    taken: list[set[int]] = []
    cluster_of = np.full(count, -1)
    for index in range(count):
        overlap = 0.0
        if leaders:
            row = overlaps[index, leaders] if overlaps is not None else \
                iou_matrix(rows.boxes[index:index + 1], rows.boxes[leaders])[0]
            best = len(row) - 1 - int(np.argmax(row[::-1]))
            overlap = row[best]
        view = view_of[index]
        if overlap <= SUPPRESSION_IOU:
            cluster_of[index] = len(leaders)
            leaders.append(index)
            taken.append({view})
        elif overlap >= MEMBER_IOU and view not in taken[best]:
            taken[best].add(view)
            cluster_of[index] = best
    members = np.flatnonzero(cluster_of >= 0)
    cluster = cluster_of[members]
    leader_rows = np.array(leaders)
    weights = rows.scores[members] ** 2
    weighted = np.zeros((len(leaders), 4), np.float32)
    np.add.at(weighted, cluster, rows.boxes[members] * weights[:, None])
    total = np.zeros(len(leaders), np.float32)
    np.add.at(total, cluster, weights)
    others = members != leader_rows[cluster]
    other = np.zeros(len(leaders), np.float32)
    np.maximum.at(other, cluster[others], rows.scores[members[others]])
    scores = (1 - AGREEMENT) * rows.scores[leader_rows] + AGREEMENT * other
    return Faces((weighted / total[:, None]).astype(np.float32),
                 rows.landmarks[leader_rows].astype(np.float32), scores.astype(np.float32))


def calibrate(scores: np.ndarray) -> np.ndarray:
    """Maps fused scores onto the calibrated scale by piecewise-linear interpolation.
    Strictly increasing, so it never changes the ranking of detections."""
    knots_in, knots_out = zip(*SCORE_KNOTS)
    return np.interp(np.clip(scores, 0, 1), knots_in, knots_out).astype(np.float32)


def unflip(faces: Faces) -> Faces:
    """Mirrors detections decoded from a horizontally flipped image back, in normalized space."""
    boxes = faces.boxes.copy()
    boxes[:, 0], boxes[:, 2] = 1 - faces.boxes[:, 2], 1 - faces.boxes[:, 0]
    landmarks = faces.landmarks.copy()
    landmarks[:, 0::2] = 1 - landmarks[:, 0::2]
    return Faces(boxes, landmarks, faces.scores)
