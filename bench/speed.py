#!/usr/bin/env python3
"""Latency of YuNet-Multiscale on one 1920x1080 frame. For other detectors see compare_speed.py.

Measured configurations (ONNX Runtime, batch 1):
  multiscale_graph_fp16 / _fp32   the fused graph alone (3 views, uint8 canvas in)
  multiscale_e2e_fp16 / _fp32     YuNetMultiscale.detect(): letterbox + graph + decode + NMS + merge

Example:
  python bench/speed.py                               # CPU
  python bench/speed.py --provider DmlExecutionProvider   # needs onnxruntime-directml
Writes results/speed_<provider>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from yunet_multiscale import YuNetMultiscale  # noqa: E402
from yunet_multiscale.detector import letterbox_top_left  # noqa: E402


def timed(run, warmup: int, iterations: int) -> dict:
    for _ in range(warmup):
        run()
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        run()
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return {"median_ms": round(statistics.median(samples), 2),
            "p90_ms": round(samples[int(0.9 * (len(samples) - 1))], 2),
            "iterations": iterations}


def pinned(path: Path, width: int, height: int, nhwc: bool) -> str:
    """Path of a copy of the model with its input pinned to batch 1 and the given size."""
    model = onnx.load(path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    current = [d.dim_value for d in dims]
    wanted = [1, height, width, 3] if nhwc else [1, 3, height, width]
    if current == wanted:
        return str(path)
    for dim, value in zip(dims, wanted):
        dim.Clear()
        dim.dim_value = value
    for output in model.graph.output:
        output.type.tensor_type.ClearField("shape")
    del model.graph.value_info[:]
    target = Path(tempfile.gettempdir()) / f"pinned_{path.stem}_{width}x{height}.onnx"
    onnx.save(model, target)
    return str(target)


def frame(path: Path | None) -> np.ndarray:
    """A 1920x1080 BGR frame: the given image letterboxed, or deterministic noise."""
    if path is None:
        return np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    image = cv2.imread(str(path))
    scale = min(1920 / image.shape[1], 1080 / image.shape[0])
    image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    out = np.zeros((1080, 1920, 3), np.uint8)
    out[:image.shape[0], :image.shape[1]] = image
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--image", type=Path, help="image letterboxed into the 1920x1080 frame")
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if args.provider not in ort.get_available_providers():
        sys.exit(f"{args.provider} not available: {ort.get_available_providers()}")
    providers = [args.provider]
    bgr = frame(args.image)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    results = {}
    canvas, _ = letterbox_top_left(np.ascontiguousarray(bgr[..., ::-1]), (1536, 864))
    for precision, suffix in (("fp16", ""), ("fp32", "_fp32")):
        fused = ort.InferenceSession(str(ROOT / f"models/yunet_fused_1536_landscape{suffix}.onnx"),
                                     options, providers=providers)
        names = [o.name for o in fused.get_outputs()]
        results[f"multiscale_graph_{precision}"] = timed(
            lambda: fused.run(names, {"image": canvas[None]}), args.warmup, args.iterations)
        detector = YuNetMultiscale(providers=providers, precision=precision)
        results[f"multiscale_e2e_{precision}"] = timed(lambda: detector.detect(bgr), args.warmup,
                                                       args.iterations)

    report = {
        "provider": args.provider,
        "onnxruntime": ort.__version__,
        "frame": "1920x1080 " + (args.image.name if args.image else "noise"),
        "machine": {"cpu": platform.processor(), "cores": os.cpu_count(),
                    "os": f"{platform.system()} {platform.release()}",
                    "python": platform.python_version()},
        "results": results,
    }
    out = ROOT / "results" / f"speed_{args.provider.replace('ExecutionProvider', '').lower()}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, value in results.items():
        print(f"{name:22} median {value['median_ms']:8.2f} ms   p90 {value['p90_ms']:8.2f} ms")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
