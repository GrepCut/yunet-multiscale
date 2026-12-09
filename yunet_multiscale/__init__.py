"""YuNet-Multiscale: multiscale test-time fusion of YuNet in one fp16 ONNX graph."""

from .decode import Faces
from .detector import DEFAULT_THRESHOLD, YuNetMultiscale

__all__ = ["DEFAULT_THRESHOLD", "Faces", "YuNetMultiscale"]
__version__ = "1.0.0"
__author__ = "Adam Ziółko"
__email__ = "adamziolko03@gmail.com"
