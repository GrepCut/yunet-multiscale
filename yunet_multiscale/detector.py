"""YuNet-Multiscale face detector.

Every image is seen at three scales: long side 384, a horizontally mirrored 960 and 1536. All
three are computed by one fused fp16 ONNX graph from a single uint8 canvas. Per-view faces are
suppressed, fused by cross-view agreement and calibrated. Sources smaller than the validated
1.5x upscale (long side < 1024) run the square 384 and mirrored 960 graphs instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .decode import HEADS, Faces, Letterbox, decode_yunet
from .merge import VIEW_FLOOR, calibrate, greedy_nms, merge_views, unflip

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
CANVAS_SIZE = 1536
#: Calibrated score threshold. 0.5 / 0.6 / 0.7 correspond to SCRFD-10G precision levels.
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class View:
    size: int
    flip: bool


#: Views inside the fused graph, in output order. The graph mirrors the 960 view as a whole box.
CANVAS_VIEWS = (View(384, False), View(960, True), View(1536, False))
#: Square single-view graphs for small sources. The 960 view mirrors its content.
SINGLE_VIEWS = (View(384, False), View(960, True))


def short_side(size: int) -> int:
    """Short side of the rectangular boxes: 9/16 of the long side, rounded up to stride 32."""
    return -(-size * 9 // (16 * 32)) * 32


def canvas_shape(width: int, height: int) -> str:
    """The canvas box that letterboxes a width x height source with the least padding."""
    if width >= height and height * 16 <= width * 9:
        return "landscape"
    if height > width and width * 16 <= height * 9:
        return "portrait"
    return "square"


def box_dimensions(size: int, shape: str) -> tuple[int, int]:
    """(width, height) of a view box."""
    return {"square": (size, size), "landscape": (size, short_side(size)),
            "portrait": (short_side(size), size)}[shape]


def within_validated_upscale(width: int, height: int) -> bool:
    """The 1536 view upscales by at most 1.5x, the largest upscale validated on WIDER FACE."""
    return CANVAS_SIZE * 2 <= max(width, height) * 3


def letterbox_top_left(image: np.ndarray, box: tuple[int, int],
                       swap_rb: bool = False) -> tuple[np.ndarray, Letterbox]:
    """Scales a 3-channel uint8 image to fit `box` (width, height), top-left aligned, zero padded.

    `swap_rb` swaps the red and blue channels after scaling, on the smaller image: bilinear
    scaling is per channel, so this equals swapping first, at a fraction of the cost.
    """
    source_h, source_w = image.shape[:2]
    box_w, box_h = box
    scale = min(box_w / source_w, box_h / source_h)
    width = int(np.clip(round(source_w * scale), 1, box_w))
    height = int(np.clip(round(source_h * scale), 1, box_h))
    if (width, height) != (source_w, source_h):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if swap_rb:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = cv2.copyMakeBorder(image, 0, box_h - height, 0, box_w - width, cv2.BORDER_CONSTANT,
                                value=(0, 0, 0))
    return canvas, Letterbox(scale, source_w, source_h)


class YuNetMultiscale:
    """Multiscale YuNet face detector over ONNX Runtime.

    >>> detector = YuNetMultiscale()
    >>> faces = detector.detect(cv2.imread("photo.jpg"))   # (N, 15) like cv2.FaceDetectorYN

    `precision` picks the graph files: "fp16" (fast on GPUs), "fp32" (fast on CPUs) or "auto",
    which is fp32 when the first provider is the CPU and fp16 otherwise.
    """

    def __init__(self, model_dir: str | Path = MODEL_DIR, providers: list[str] | None = None,
                 precision: str = "auto"):
        self.model_dir = Path(model_dir)
        self.providers = providers or ["CPUExecutionProvider"]
        if precision == "auto":
            precision = "fp32" if self.providers[0] == "CPUExecutionProvider" else "fp16"
        if precision not in ("fp16", "fp32"):
            raise ValueError(f"precision must be auto, fp16 or fp32, not {precision!r}")
        self.precision = precision
        self._sessions: dict[str, ort.InferenceSession] = {}

    def _session(self, stem: str) -> ort.InferenceSession:
        name = f"{stem}_fp32.onnx" if self.precision == "fp32" else f"{stem}.onnx"
        if name not in self._sessions:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            self._sessions[name] = ort.InferenceSession(
                str(self.model_dir / name), options, providers=self.providers)
        return self._sessions[name]

    def views(self, image: np.ndarray, bgr: bool = False) -> list[Faces]:
        """Suppressed per-view faces of a uint8 image (RGB, or BGR with `bgr=True`), in
        normalized source coordinates."""
        height, width = image.shape[:2]
        if within_validated_upscale(width, height):
            return self._canvas_views(image, bgr)
        return self._single_views(image, bgr)

    def _canvas_views(self, image: np.ndarray, bgr: bool) -> list[Faces]:
        shape = canvas_shape(image.shape[1], image.shape[0])
        canvas, letterbox = letterbox_top_left(image, box_dimensions(CANVAS_SIZE, shape),
                                               swap_rb=bgr)
        suffix = "" if shape == "square" else f"_{shape}"
        session = self._session(f"yunet_fused_{CANVAS_SIZE}{suffix}")
        names = [f"{view.size}_{head}" for view in CANVAS_VIEWS for head in HEADS]
        outputs = session.run(names, {"image": canvas[None]})
        views = []
        for index, view in enumerate(CANVAS_VIEWS):
            box_w, box_h = box_dimensions(view.size, shape)
            branch = Letterbox(letterbox.scale * view.size / CANVAS_SIZE,
                               letterbox.source_width, letterbox.source_height)
            heads = outputs[index * len(HEADS):(index + 1) * len(HEADS)]
            candidates = decode_yunet(heads, (box_w, box_h), branch, VIEW_FLOOR,
                                      float(box_w) if view.flip else None)
            views.append(greedy_nms(candidates))
        return views

    def _single_views(self, image: np.ndarray, bgr: bool) -> list[Faces]:
        views = []
        for view in SINGLE_VIEWS:
            source = cv2.flip(image, 1) if view.flip else image
            canvas, letterbox = letterbox_top_left(source, (view.size, view.size), swap_rb=not bgr)
            blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)
            outputs = self._session(f"yunet_{view.size}").run(list(HEADS), {"input": blob})
            faces = greedy_nms(decode_yunet(outputs, (view.size, view.size), letterbox, VIEW_FLOOR))
            views.append(unflip(faces) if view.flip else faces)
        return views

    def detect_normalized(self, image: np.ndarray, score_threshold: float = DEFAULT_THRESHOLD,
                          calibrated: bool = True, bgr: bool = False) -> Faces:
        """Fused faces of a uint8 image (RGB, or BGR with `bgr=True`) in normalized coordinates.

        With `calibrated=False` scores are the raw fused scores (same ranking).
        """
        faces = merge_views(self.views(image, bgr))
        if calibrated:
            faces.scores = calibrate(faces.scores)
        return faces.take(faces.scores >= score_threshold)

    def detect(self, image: np.ndarray, score_threshold: float = DEFAULT_THRESHOLD,
               bgr: bool = True, calibrated: bool = True) -> np.ndarray:
        """Faces of a uint8 image as an (N, 15) float32 array in pixels, the
        cv2.FaceDetectorYN layout: x, y, w, h, 5 x (landmark x, y), score."""
        faces = self.detect_normalized(image, score_threshold, calibrated, bgr)
        height, width = image.shape[:2]
        scale = np.array([width, height], np.float32)
        boxes = faces.boxes.reshape(-1, 2, 2) * scale
        xywh = np.concatenate([boxes[:, 0], boxes[:, 1] - boxes[:, 0]], 1)
        landmarks = (faces.landmarks.reshape(-1, 5, 2) * scale).reshape(-1, 10)
        return np.concatenate([xywh, landmarks, faces.scores[:, None]], 1).astype(np.float32)
