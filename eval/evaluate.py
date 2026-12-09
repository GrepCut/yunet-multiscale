"""WIDER FACE validation AP (easy / medium / hard).

A vectorized port of the protocol used by the official WIDER FACE evaluation and by OpenCV Zoo's
tools/eval/datasets/widerface.py: global min-max score normalization, IoU >= 0.5 with the
(+1 pixel) box-overlap convention, ignored faces outside each setting's keep list, 1000 score
thresholds and VOC all-point interpolated AP.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

SETTINGS = ("easy", "medium", "hard")
THRESH_NUM = 1000


def load_ground_truth(gt_dir: Path) -> dict:
    """Events, files, boxes and per-setting keep lists from eval_tools/ground_truth."""
    gt_dir = Path(gt_dir)
    face = loadmat(gt_dir / "wider_face_val.mat")
    return {
        "events": [str(e[0][0]) for e in face["event_list"]],
        "files": [[str(f[0][0]) for f in files[0]] for files in face["file_list"]],
        "boxes": [[b[0].astype(np.float64) for b in boxes[0]] for boxes in face["face_bbx_list"]],
        "keep": {s: [[k[0].reshape(-1) for k in keep[0]] for keep in
                     loadmat(gt_dir / f"wider_{s}_val.mat")["gt_list"]] for s in SETTINGS},
    }


def overlaps(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """(P, G) IoU of x1, y1, x2, y2 boxes with the +1 pixel convention of the reference code."""
    iw = np.minimum(pred[:, None, 2], gt[None, :, 2]) - np.maximum(pred[:, None, 0], gt[None, :, 0]) + 1
    ih = np.minimum(pred[:, None, 3], gt[None, :, 3]) - np.maximum(pred[:, None, 1], gt[None, :, 1]) + 1
    inter = np.where((iw > 0) & (ih > 0), iw * ih, 0.0)
    area_p = (pred[:, 2] - pred[:, 0] + 1) * (pred[:, 3] - pred[:, 1] + 1)
    area_g = (gt[:, 2] - gt[:, 0] + 1) * (gt[:, 3] - gt[:, 1] + 1)
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(inter > 0, inter / union, 0.0)


def image_eval(pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray, iou_thresh: float):
    """Per-prediction cumulative recall count and proposal flags (-1 = matched an ignored face)."""
    p = pred[:, :4].copy()
    p[:, 2:] += p[:, :2]
    g = gt.copy()
    g[:, 2:] += g[:, :2]
    iou = overlaps(p, g)
    best = iou.argmax(1)
    best_iou = iou[np.arange(len(p)), best]
    recall = np.zeros(len(g))
    proposal = np.ones(len(p))
    pred_recall = np.zeros(len(p))
    hits = 0
    for h in range(len(p)):
        if best_iou[h] >= iou_thresh:
            m = best[h]
            if ignore[m] == 0:
                if recall[m] == 1:
                    hits -= 1
                recall[m] = -1
                proposal[h] = -1
            elif recall[m] == 0:
                recall[m] = 1
                hits += 1
        pred_recall[h] = hits
    return pred_recall, proposal


def image_pr(scores: np.ndarray, proposal: np.ndarray, pred_recall: np.ndarray) -> np.ndarray:
    """(THRESH_NUM, 2) proposals and recalled faces at every threshold; scores sorted descending."""
    thresholds = 1 - (np.arange(THRESH_NUM) + 1) / THRESH_NUM
    counts = np.searchsorted(-scores, -thresholds, side="right")
    proposals = np.concatenate([[0], np.cumsum(proposal == 1)])
    recalled = np.concatenate([[0], pred_recall])
    return np.stack([proposals[counts], recalled[counts]], 1)


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def evaluate(predictions: dict[str, np.ndarray], gt: dict, iou_thresh: float = 0.5) -> dict:
    """AP per setting plus PR curves.

    `predictions` maps "event/image_stem" to an (N, 5) array x, y, w, h, score in pixels.
    Scores are min-max normalized over the whole dataset, as in the reference code.
    """
    all_scores = np.concatenate([p[:, 4] for p in predictions.values() if len(p)] or [np.zeros(1)])
    low, high = float(all_scores.min()), float(all_scores.max())
    span = high - low if high > low else 1.0
    prepared = {}
    for key, pred in predictions.items():
        pred = pred[np.argsort(-pred[:, 4], kind="stable")].astype(np.float64)
        pred[:, 4] = (pred[:, 4] - low) / span
        prepared[key] = pred
    results = {}
    for setting in SETTINGS:
        curve = np.zeros((THRESH_NUM, 2))
        count_face = 0
        for e, event in enumerate(gt["events"]):
            for j, name in enumerate(gt["files"][e]):
                gt_boxes = gt["boxes"][e][j]
                keep = gt["keep"][setting][e][j]
                count_face += len(keep)
                pred = prepared.get(f"{event}/{name}")
                if pred is None:
                    raise KeyError(f"missing prediction for {event}/{name}")
                if len(gt_boxes) == 0 or len(pred) == 0:
                    continue
                ignore = np.zeros(len(gt_boxes))
                if len(keep):
                    ignore[keep - 1] = 1
                pred_recall, proposal = image_eval(pred, gt_boxes, ignore, iou_thresh)
                curve += image_pr(pred[:, 4], proposal, pred_recall)
        precision = np.divide(curve[:, 1], curve[:, 0], out=np.zeros(THRESH_NUM),
                              where=curve[:, 0] > 0)
        recall = curve[:, 1] / count_face
        results[setting] = {"ap": voc_ap(recall, precision), "faces": count_face,
                            "precision": precision.tolist(), "recall": recall.tolist()}
    return results
