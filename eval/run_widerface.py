#!/usr/bin/env python3
"""Run a detector over WIDER FACE val and report easy / medium / hard AP.

Methods:
  multiscale   YuNet-Multiscale (this repo); every merged face, raw fused score
  yunet        plain YuNet 2026may through cv2.FaceDetectorYN at native resolution
               (OpenCV Zoo tools/eval settings: --conf 0.3 --nms 0.45 --topk 5000)

Example:
  python eval/run_widerface.py multiscale
  python eval/run_widerface.py yunet --conf 0.3 --name yunet_zoo
Writes results/widerface_<name>.json (AP + PR curves) and caches predictions in outputs/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from evaluate import evaluate, load_ground_truth  # noqa: E402
from yunet_multiscale import YuNetMultiscale  # noqa: E402


def yunet_detector(conf: float, nms: float, topk: int):
    model = str(ROOT / "models/face_detection_yunet_2026may.onnx")
    detector = cv2.FaceDetectorYN.create(model, "", (320, 320), conf, nms, topk)

    def detect(image: np.ndarray) -> np.ndarray:
        detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = detector.detect(image)
        return np.zeros((0, 5), np.float32) if faces is None else faces[:, [0, 1, 2, 3, 14]]

    return detect


def multiscale_detector(providers: list[str], precision: str):
    detector = YuNetMultiscale(providers=providers, precision=precision)

    def detect(image: np.ndarray) -> np.ndarray:
        faces = detector.detect(image, score_threshold=0.0, calibrated=False)
        return faces[:, [0, 1, 2, 3, 14]]

    return detect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("method", choices=["multiscale", "yunet"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--name", help="result name (default: the method)")
    parser.add_argument("--conf", type=float, default=0.3, help="yunet score threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="yunet NMS IoU")
    parser.add_argument("--topk", type=int, default=5000, help="yunet top-k")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="multiscale ORT provider")
    parser.add_argument("--precision", default="fp16", choices=["auto", "fp16", "fp32"],
                        help="multiscale graph precision (default fp16, the shipped GPU graphs)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    args = parser.parse_args()
    name = args.name or args.method

    gt = load_ground_truth(args.data / "eval_tools/ground_truth")
    images = args.data / "WIDER_val/images"
    detect = (yunet_detector(args.conf, args.nms, args.topk) if args.method == "yunet"
              else multiscale_detector([args.provider], args.precision))
    keys = [f"{event}/{file}" for e, event in enumerate(gt["events"]) for file in gt["files"][e]]
    if args.limit:
        keys = keys[:args.limit]

    predictions: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    for index, key in enumerate(keys, 1):
        image = cv2.imread(str(images / f"{key}.jpg"))
        if image is None:
            raise FileNotFoundError(images / f"{key}.jpg")
        predictions[key] = detect(image)
        if index % 250 == 0:
            print(f"{index}/{len(keys)}  {time.perf_counter() - started:.0f}s", flush=True)
    elapsed = time.perf_counter() - started

    cache = ROOT / "outputs" / f"predictions_{name}.npz"
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **{k.replace("/", "|"): v for k, v in predictions.items()})
    if args.limit:
        print(f"smoke test done: {len(keys)} images in {elapsed:.0f}s, "
              f"{sum(map(len, predictions.values()))} detections")
        return

    results = evaluate(predictions, gt)
    summary = {setting: round(results[setting]["ap"], 4) for setting in results}
    report = {
        "name": name,
        "method": args.method,
        "settings": vars(args) | {"data": "WIDER FACE val (3226 images)"},
        "ap": summary,
        "images": len(keys),
        "seconds": round(elapsed, 1),
        "cv2": cv2.__version__,
        "curves": {s: {"precision": r["precision"], "recall": r["recall"]} for s, r in results.items()},
    }
    report["settings"].pop("data", None)
    out = ROOT / "results" / f"widerface_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"{name}: easy {summary['easy']:.4f}  medium {summary['medium']:.4f}  "
          f"hard {summary['hard']:.4f}  ({elapsed:.0f}s)  -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
