"""Geometry interfaces only: no corner model, homography estimation or image warp."""
from typing import Protocol
from .results import ComponentResult, ImageFrame, PlateProposal, Quad, RectifiedPlate, RunContext


class CornerEstimator(Protocol):
    def estimate(self, frame: ImageFrame, proposal: PlateProposal,
                 context: RunContext) -> ComponentResult[Quad]:
        """Predict ordered physical corners without consulting annotations at inference."""
        ...


class PlateRectifier(Protocol):
    def rectify(self, frame: ImageFrame, quad: Quad, output_size: tuple[int,int],
                context: RunContext) -> ComponentResult[RectifiedPlate]:
        """output_size is (width,height); return a named source-to-destination transform."""
        ...
