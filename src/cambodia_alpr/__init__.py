"""Cambodian ALPR - Consolidated Standalone Pipeline Package."""

__version__ = "2.0.0"

from . import engine
from . import pipeline
from . import image_pipeline
from . import detection
from . import classification
from . import ocr
from . import geometry
from . import results
from . import provision
from .engine import ConsolidatedEngine, PredictionResult

__all__ = [
    "engine",
    "pipeline",
    "image_pipeline",
    "detection",
    "classification",
    "ocr",
    "geometry",
    "results",
    "provision",
    "ConsolidatedEngine",
    "PredictionResult",
    "__version__"
]
