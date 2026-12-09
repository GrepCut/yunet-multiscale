# YuNet-Multiscale

A small, fast face detector for ONNX Runtime: YuNet run at three scales inside one ONNX graph. **81.4 hard AP on WIDER FACE**, 0.23 MB of weights, 3.8 ms per 1080p frame on GPU, MIT license.

Adam Ziółko, [GrepCut](https://grepcut.com/en).
<a href="https://www.linkedin.com/in/adam-zi%C3%B3%C5%82ko-9b6603351/"><img src="https://img.shields.io/badge/LinkedIn-Adam%20Zi%C3%B3%C5%82ko-0A66C2?logo=linkedin&amp;logoColor=fff&amp;style=flat" alt="LinkedIn: Adam Ziółko" /></a>
<a href="https://grepcut.com/en"><img src="https://img.shields.io/badge/GrepCut-grepcut.com-111?logo=google-chrome&amp;logoColor=fff&amp;style=flat" alt="GrepCut" /></a>

Built on [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (Wu, Peng, Yu). The weights are not retrained: the gain of +6.3 AP on WIDER FACE hard comes from multiscale test-time fusion alone. The detector runs in the smart-crop engine of [Open Clipper](https://github.com/GrepCut/OpenClipper), where it replaced SCRFD-10G.

| Model | Easy | Medium | Hard | GPU ms | CPU ms | ONNX file | License |
|---|---:|---:|---:|---:|---:|---:|---|
| **YuNet-Multiscale** | **90.50** | **89.07** | **81.36** | **3.8** | **41.9** | 0.4 MB | MIT |
| YuNet (OpenCV Zoo) | 88.44 | 86.57 | 75.04 | 2.9 | 9.6 | 0.2 MB | MIT |
| SCRFD-10G | 95.16 | 93.87 | 83.05 | 5.3 | 74.7 | 16.1 MB | non-commercial |
| CenterFace | 92.2 | 91.1 | 78.2 | 7.5 | 116.4 | 7.2 MB | MIT |

<sub>WIDER FACE val AP. YuNet rows measured here; SCRFD (VGA) and CenterFace (single scale) as published. Times are the network alone on a 1080p frame, RTX 3070 Laptop (DirectML) and Ryzen 7 5800H. Details in <a href="#benchmarks">Benchmarks</a>.</sub>

## Quick start

```bash
pip install -r requirements.txt
python examples/detect.py photo.jpg            # writes photo_faces.jpg
```

```python
import cv2
from yunet_multiscale import YuNetMultiscale

detector = YuNetMultiscale()                    # CPU, fp32 graphs
# YuNetMultiscale(providers=["DmlExecutionProvider"])   GPU, fp16 graphs (also CUDAExecutionProvider)
# precision="fp16" / "fp32" overrides the automatic choice
faces = detector.detect(cv2.imread("photo.jpg"), score_threshold=0.5)
# (N, 15) float32, same layout as cv2.FaceDetectorYN:
# x, y, w, h, right eye, left eye, nose, right mouth corner, left mouth corner (x, y each), score
```

`score_threshold` is on the calibrated scale (see below). 0.5 is the default; 0.7 trades recall for precision.

## How it works

The learned weights are the original OpenCV Zoo `face_detection_yunet_2026may` weights, bit for bit. Three things are added around them.

**Fused three-scale graph.** One uint8 RGB canvas goes in: the frame letterboxed into 1536 px. Inside the graph it is turned into three views, each processed by its own copy of YuNet: 384 px (exact 4×4 average pool), 960 px (linear 5/8 resize, mirrored horizontally) and 1536 px (full size). All 36 heads come out of one call, and colour conversion, scaling and mirroring run on the device. The graph ships in fp16 for GPUs and fp32 for CPUs; both give the same AP.

**Cross-view agreement fusion.** Each view is decoded and filtered with greedy NMS (IoU 0.4). Detections are then clustered across views (leader IoU > 0.4, at most one member per view at IoU ≥ 0.5). The fused box is the score²-weighted mean of the cluster, and the fused score is `0.65 · leader + 0.35 · best other view`. A face found by a single view is discounted, which suppresses the false positives that plain multiscale testing adds.

**Score calibration.** Fused scores are mapped piecewise-linearly so that thresholds 0.5 / 0.6 / 0.7 / 0.8 give the precision of SCRFD-10G at the same thresholds on a WIDER FACE holdout. Pipelines tuned on SCRFD can switch without retuning. The mapping is strictly increasing and does not change AP.

## Benchmarks

### WIDER FACE validation (3226 images)

| Detector | Easy | Medium | Hard |
|---|---:|---:|---:|
| YuNet 2026may, OpenCV Zoo settings (conf 0.3, NMS 0.45) | 88.44 | 86.57 | 75.04 |
| YuNet 2026may, conf 0.05 | 88.75 | 87.22 | 77.32 |
| **YuNet-Multiscale** (fp16 and fp32) | **90.50** | **89.07** | **81.36** |
| Δ vs OpenCV Zoo settings | +2.06 | +2.50 | +6.32 |

All rows use the same evaluator (`eval/evaluate.py`), a port of the official protocol: IoU 0.5, ignore sets, 1000 thresholds, VOC AP. The first row reproduces the OpenCV Zoo table (88.44 / 86.56 / 75.03) within 0.01 AP. The second row uses the same score floor as YuNet-Multiscale, so the gain is not an effect of the lower threshold. Raw results and PR curves are in [`results/`](results/).

### Precision

The cross-view agreement fusion mainly removes false positives. At the same recall, YuNet-Multiscale produces about half as many false detections as single-scale YuNet:

| Recall (WIDER FACE hard) | YuNet-Multiscale precision | YuNet precision | False detections |
|---:|---:|---:|---|
| 60% | **97.3%** | 94.5% | 2.7% vs 5.5% |
| 70% | **91.6%** | 84.2% | 8.4% vs 15.8% |
| 75% | **84.5%** | 70.7% | 15.5% vs 29.3% |

At 95% precision it finds 65.8% of the faces, compared with 59.1% for YuNet. At the default calibrated threshold of 0.5, precision is 97.1% and recall is 60.8%. The hard setting counts every annotated face, many of them only a few pixels tall, so recall is low for every detector at a strict threshold.

<sub>Read off the hard-setting PR curves in <code>results/</code> (YuNet: conf 0.05 run; the conf 0.3 run gives the same precision). Only the hard setting is shown: in the easy and medium settings, correct detections of harder faces count as false positives, so their precision understates every detector.</sub>

### Comparison with other face detectors

| Detector | License | Size | Test setting | Easy | Medium | Hard |
|---|---|---:|---|---:|---:|---:|
| [TinaFace](https://github.com/Media-Smart/vedadet) R50-FPN-GN-DCN | Apache-2.0 | ~38 M params | 1100×1650 input | 96.3 | 95.7 | 93.0 |
| [CenterFace](https://github.com/Star-Clouds/CenterFace) | MIT | 7.3 MB | multi-scale + flip | 93.5 | 92.4 | 87.5 |
| [SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)-34GF | non-commercial ¹ | 9.8 M params | single scale, VGA | 96.06 | 94.92 | 85.29 |
| [Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface) ResNet-50 | no license file | – | single scale, original size | 95.48 | 94.04 | 84.43 |
| SCRFD-10GF | non-commercial ¹ | 3.86 M params | single scale, VGA | 95.16 | 93.87 | 83.05 |
| [YOLOv5s-Face](https://github.com/deepcam-cn/yolov5-face) | GPL-3.0 | 7.1 M params | single scale, VGA | 94.67 | 92.75 | 83.03 |
| SCRFD-0.5GF | non-commercial ¹ | 0.57 M params | single scale, original size | 90.91 | 89.49 | 82.03 |
| **YuNet-Multiscale** | **MIT** | **0.23 MB** | 3 scales, original size, *measured here* | **90.50** | **89.07** | **81.36** |
| CenterFace | MIT | 7.3 MB | single scale, original size | 92.2 | 91.1 | 78.2 |
| [LFFD](https://github.com/YonghaoHe/LFFD-A-Light-and-Fast-Face-Detector-for-Edge-Devices) | MIT | – | single scale, original size | 91.0 | 88.1 | 78.0 |
| [libfacedetection](https://github.com/ShiqiYu/libfacedetection) (YuNet, C++) | BSD-3-Clause | – | original size, conf 0.02 | 88.7 | 87.1 | 76.8 |
| YuNet (OpenCV Zoo) | MIT | 0.23 MB | original size, conf 0.3, *measured here* | 88.44 | 86.57 | 75.04 |
| [Ultra-Light-Fast-Generic-Face-Detector-1MB](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB) RFB | MIT | 1.1 MB | single scale, VGA | 85.5 | 82.2 | 57.9 |

Larger models (TinaFace, multi-scale CenterFace, SCRFD, YOLOv5-Face) are more accurate and 30× to 150× larger. Among the permissively licensed detectors under 1 MB listed here, YuNet-Multiscale has the highest medium and hard AP; against SCRFD-0.5GF at the same native-resolution setting it is within 0.7 AP on every subset, with a tenth of the weights.

<sub>Rows not marked *measured here* are published by each project and use different test settings; more scales and larger inputs raise AP. Size of YuNet-Multiscale is the YuNet weights in fp32; the fused graphs hold three copies (0.4 MB fp16, 0.7 MB fp32). TinaFace parameter count from the SCRFD README. ¹ InsightFace code is MIT, but models trained on its annotations are for non-commercial research only (<a href="https://github.com/deepinsight/insightface#license">license</a>). All these models are trained on WIDER FACE, whose images are licensed for non-commercial research. This is not legal advice.</sub>

### Speed

| Detector | Input | GPU (DirectML) | CPU | Hard AP | License |
|---|---|---:|---:|---:|---|
| **YuNet-Multiscale**, fp16 graph (3 scales) | 1536×864 | **3.8 ms** | 58.0 ms | **81.36** | MIT |
| **YuNet-Multiscale**, fp32 graph (3 scales) | 1536×864 | 5.3 ms | **41.9 ms** | **81.36** | MIT |
| SCRFD-10G | 640×640 (VGA) | 5.3 ms | 74.7 ms | 83.05 (VGA) | non-commercial |
| SCRFD-10G | 1024×576 (original size) | 7.3 ms | 104.4 ms | – ¹ | non-commercial |
| CenterFace | 1024×576 (original size) | 7.5 ms | 116.4 ms | 78.2 | MIT |
| YuNet, single scale | 1024×576 (original size) | 2.9 ms | 9.6 ms | 75.04 | MIT |
| Ultra-Light RFB-640 | 640×480 (VGA) | 1.8 ms | 13.7 ms | 57.9 | MIT |

On GPU the three-scale graph is 1.4× faster than SCRFD-10G at VGA and about 2× faster than SCRFD-10G and CenterFace at original size. On CPU (fp32 graph) it is 1.8× faster than SCRFD-10G at VGA. `YuNetMultiscale` picks fp32 graphs on CPU and fp16 graphs on GPU.

End to end (BGR frame in, fused faces out) with the NumPy reference implementation in this repository, 1080p frame: **11.2 ms** on GPU (~90 FPS) and 54.6 ms on CPU (~18 FPS). Pre- and post-processing account for 7–8 ms of that; the production implementation in Open Clipper is written in Rust.

<sub>¹ The SCRFD README gives no original-size AP for SCRFD-10G. Ryzen 7 5800H, RTX 3070 Laptop GPU; ONNX Runtime 1.32 (CPU) and 1.24 (DirectML). Network only, batch 1, median of 200–500 runs after warm-up, each model at the input size of its published AP (16:9 equivalent for a 1080p frame). CPU times vary by about ±20% between sessions with power and thermal state. Results in <code>results/compare_speed_*.json</code> and <code>results/speed_*.json</code>.</sub>

## Models

| File | Input | Use |
|---|---|---|
| `models/yunet_fused_1536_landscape.onnx` | `image` uint8 `[1, 864, 1536, 3]` RGB | frames with aspect ≥ 16:9 |
| `models/yunet_fused_1536_portrait.onnx` | `image` uint8 `[1, 1536, 864, 3]` RGB | frames with aspect ≤ 9:16 |
| `models/yunet_fused_1536.onnx` | `image` uint8 `[1, 1536, 1536, 3]` RGB | any other aspect |
| `models/yunet_384.onnx`, `models/yunet_960.onnx` | `input` float32 `[1, 3, S, S]` BGR 0..255 | small sources (long side < 1024) and tiles |
| `models/*_fp32.onnx` | same as the file without `_fp32` | fp32 versions for CPUs |
| `models/face_detection_yunet_2026may.onnx` | dynamic | unmodified OpenCV Zoo source model |
| `models/manifest.json` | | sha256, IO and parity data for every file |

The fused graphs output twelve YuNet heads per view, prefixed `384_`, `960_`, `1536_`: `cls_{8,16,32}`, `obj_*`, `bbox_*`, `kps_*`. The image is letterboxed top-left: the long side is scaled to fit and the right/bottom is zero padded.

## Reproduce

```bash
# 1. Rebuild every model from the OpenCV Zoo source. Byte-identical output, parity checks included.
pip install onnx onnxconverter-common
python scripts/prepare_yunet_multiscale.py

# 2. WIDER FACE val: put WIDER_val/ and eval_tools/ground_truth/ under data/
#    (WIDER_val.zip from https://huggingface.co/datasets/CUHK-CSE/wider_face,
#     eval_tools.zip from http://shuoyang1213.me/WIDERFACE/)
python eval/run_widerface.py yunet --conf 0.3 --name yunet_zoo
python eval/run_widerface.py yunet --conf 0.05 --name yunet_low
python eval/run_widerface.py multiscale
python eval/run_widerface.py multiscale --precision fp32 --name multiscale_fp32

# 3. Speed
python bench/speed.py --image <some image>
python bench/speed.py --image <some image> --provider DmlExecutionProvider   # with onnxruntime-directml
python bench/compare_speed.py [--provider DmlExecutionProvider]   # other detectors, see the script
```

WIDER FACE images are for non-commercial research use and are not included. `bench/compare_speed.py` explains where to get each third-party model; none are included.

## Limitations

- The 1536 view upscales sources by at most 1.5× (validated on WIDER FACE, ~1024 px images). Smaller sources fall back to the 384 + mirrored 960 graphs.
- Fused landmarks come from the cluster leader. If the leader is from the mirrored view, left/right eye and mouth labels are swapped; use the landmark extent, or re-run a single view for labelled landmarks.
- YuNet is specified for faces of about 10–300 px in its input. The three views widen that range, but the smallest faces in WIDER hard remain the main source of misses.
- Score calibration was fitted against SCRFD-10G on a WIDER FACE holdout. On very different footage the absolute score meaning may drift; the ranking does not.

## License and citation

MIT, see [LICENSE](LICENSE). Author: Adam Ziółko (GrepCut, [adamziolko03@gmail.com](mailto:adamziolko03@gmail.com)). YuNet's original MIT notice (Copyright (c) 2020 Shiqi Yu) is kept there and in [`models/LICENSE-YuNet`](models/LICENSE-YuNet).

If you use this work, please cite YuNet:

```bibtex
@article{wu2023yunet,
  title={YuNet: A Tiny Millisecond-level Face Detector},
  author={Wu, Wei and Peng, Hanyang and Yu, Shiqi},
  journal={Machine Intelligence Research},
  volume={20}, number={5}, pages={656--665}, year={2023}, publisher={Springer}
}
```

and this repository:

```bibtex
@misc{ziolko2026yunetmultiscale,
  title={YuNet-Multiscale: Multiscale Test-Time Fusion of YuNet in One ONNX Graph},
  author={Zi{\'o}{\l}ko, Adam},
  year={2026},
  howpublished={\url{https://github.com/GrepCut/yunet-multiscale}}
}
```
