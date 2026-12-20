"""Plate proposals may be obtained without a successful vehicle-category prediction."""
from typing import Protocol
from .results import ComponentResult, ImageFrame, PlateProposal, RunContext, VehicleDetection


class PlateLocalizer(Protocol):
    def locate(self, frame: ImageFrame, context: RunContext,
               vehicles: tuple[VehicleDetection, ...] = ()) -> ComponentResult[tuple[PlateProposal, ...]]:
        """Explicitly retain coordinate frame, geometry origin, scores and optional vehicle hints."""
        ...
