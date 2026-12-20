"""Reliability interfaces. No confidence fitting, thresholding or recovery logic."""
from typing import Protocol
from .results import ComponentResult, Confidence, RunContext, VehiclePlateRecord


class CorrectnessEstimator(Protocol):
    def estimate(self, record: VehiclePlateRecord, context: RunContext) -> ComponentResult[Confidence]:
        """Consume inference evidence only; calibrated output requires verified fitted-artifact provenance."""
        ...


class RecognitionPolicy(Protocol):
    def decide(self, record: VehiclePlateRecord, context: RunContext) -> ComponentResult[str]:
        """Future accept/review/reject/recover decision, with policy version and reason."""
        ...
