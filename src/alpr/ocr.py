"""Number-region and OCR interfaces; no decoder or correction implementation."""
from typing import Protocol
from .results import Box, ComponentResult, Quad, RecognitionInput, RectifiedPlate, RunContext, TextPrediction


class NumberRegionLocalizer(Protocol):
    def locate(self, plate: RectifiedPlate, context: RunContext) -> ComponentResult[Box | Quad]:
        """Optional adapter requirement, not a hard-coded mandatory V2 stage."""
        ...


class PlateNumberRecognizer(Protocol):
    def recognize(self, inputs: RecognitionInput, context: RunContext) -> ComponentResult[TextPrediction]:
        """Report unavailable confidence as None; preserve vocabulary/decoder identities."""
        ...
