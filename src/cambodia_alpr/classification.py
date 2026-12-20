"""PC interface independent of OCR text success; adapter input requirements remain explicit."""
from typing import Protocol
from .results import ComponentResult, LabelPrediction, RecognitionInput, RunContext


class PlateCategoryClassifier(Protocol):
    def classify(self, inputs: RecognitionInput, context: RunContext) -> ComponentResult[LabelPrediction]:
        """A legacy masked adapter may require number geometry, but not successful OCR text."""
        ...
