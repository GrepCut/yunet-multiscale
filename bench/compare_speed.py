#!/usr/bin/env python3
"""Model latency of YuNet-Multiscale vs other face detectors on the same machine.

Each third-party model runs at the input size its published WIDER FACE accuracy was measured at
(or the 16:9 equivalent for a 1920x1080 frame). Times are one ONNX Runtime call on a random
input of that size: the network alone, without pre/post-processing, for every model including
ours.

Third-party models are not part of this repository. Put them in data/third_party/:
  centerface.onnx          https://github.com/Star-Clouds/CenterFace (models/onnx, MIT)
  version-RFB-640.onnx     https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB
                           (models/onnx, MIT)
  scrfd_10g_bnkps.onnx     InsightFace SCRFD-10G with keypoints (non-commercial weights)
Missing files are skipped.

Example:
  python bench/compare_speed.py
  python bench/compare_speed.py --provider DmlExecutionProvider   # needs onnxruntime-directml
Writes results/compare_speed_<provider>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from speed import pinned, timed  # noqa: E402

THIRD_PARTY = ROOT / "data" / "third_party"

MODELS = (
    ("YuNet-Multiscale fp16 (3 views)", ROOT / "models/yunet_fused_1536_landscape.onnx",
     (1536, 864), "uint8", "the whole 3-scale pipeline graph, 1920x1080 frame"),
    ("YuNet-Multiscale fp32 (3 views)", ROOT / "models/yunet_fused_1536_landscape_fp32.onnx",
     (1536, 864), "uint8", "the whole 3-scale pipeline graph, 1920x1080 frame"),
    ("YuNet single scale", ROOT / "models/face_detection_yunet_2026may.onnx",
     (1024, 576), "float32", "original-size setting, 1024 px wide"),
    ("SCRFD-10G (VGA)", THIRD_PARTY / "scrfd_10g_bnkps.onnx",
     (640, 640), "float32", "VGA setting of its published AP, 640 box"),
    ("SCRFD-10G (original size)", THIRD_PARTY / "scrfd_10g_bnkps.onnx",
     (1024, 576), "float32", "original-size setting, 1024 px wide"),
    ("CenterFace (original size)", THIRD_PARTY / "centerface.onnx",
     (1024, 576), "float32", "single-scale original-size setting, 1024 px wide"),
    ("Ultra-Light RFB-640", THIRD_PARTY / "version-RFB-640.onnx",
     (640, 480), "float32", "VGA setting of its published AP, fixed 640x480 input"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if args.provider not in ort.get_available_providers():
        sys.exit(f"{args.provider} not available: {ort.get_available_providers()}")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    rng = np.random.default_rng(0)
    results = {}
    for name, path, (width, height), dtype, note in MODELS:
        if not path.exists():
            print(f"{name:34} skipped (missing {path.relative_to(ROOT)})")
            continue
        nhwc = dtype == "uint8"
        session = ort.InferenceSession(pinned(path, width, height, nhwc), options,
                                       providers=[args.provider])
        shape = (1, height, width, 3) if nhwc else (1, 3, height, width)
        feed = {session.get_inputs()[0].name:
                rng.integers(0, 256, shape, dtype=np.uint8) if nhwc
                else rng.uniform(0, 255, shape).astype(np.float32)}
        result = timed(lambda: session.run(None, feed), args.warmup, args.iterations)
        results[name] = {**result, "input": f"{width}x{height}", "note": note,
                         "file_mb": round(path.stat().st_size / 2 ** 20, 2)}
        print(f"{name:34} {width}x{height:<5} median {result['median_ms']:7.2f} ms   "
              f"p90 {result['p90_ms']:7.2f} ms")
    report = {"provider": args.provider, "onnxruntime": ort.__version__, "results": results}
    out = ROOT / "results" / f"compare_speed_{args.provider.replace('ExecutionProvider', '').lower()}.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
