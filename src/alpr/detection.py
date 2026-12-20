"""Vehicle detection interface; implementation and weight loading are deferred."""
from typing import Protocol
from .results import ComponentResult, ImageFrame, RunContext, VehicleDetection


class VehicleDetector(Protocol):
    def detect(self, frame: ImageFrame, context: RunContext) -> ComponentResult[tuple[VehicleDetection, ...]]:
        """Return all retained candidates in frame coordinates, not a forced single target."""
        ...
