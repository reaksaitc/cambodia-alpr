"""Quality interface: no blur, readability or enhancement algorithm is implemented."""
from typing import Protocol
from .results import ComponentResult, QualityAssessment, RectifiedPlate, RunContext


class ImageQualityAssessor(Protocol):
    def assess(self, plate: RectifiedPlate, context: RunContext) -> ComponentResult[QualityAssessment]:
        """Return named measurements with units; an uncalibrated quality score is not correctness probability."""
        ...
