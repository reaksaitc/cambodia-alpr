"""Research-only evaluation contracts; expected values never enter inference requests."""
from dataclasses import dataclass
from typing import Mapping, Protocol
from .results import InferenceResult, Quad


@dataclass(frozen=True)
class EvaluationTarget:
    sample_id: str
    image_sha256: str
    identity_group: tuple[str,str]
    expected_fields: Mapping[str,str]
    annotation_quad: Quad | None
    partition_id: str
    evaluation_role: str


@dataclass(frozen=True)
class BenchmarkSpec:
    device: str
    warmup_count: int
    measured_repeats: int
    include_decode: bool
    include_render: bool
    synchronize_accelerator: bool


class Evaluator(Protocol):
    def score(self, result: InferenceResult, target: EvaluationTarget) -> Mapping[str, object]:
        """Future matching/scoring implementation; retain failures in declared denominators."""
        ...


class Benchmarker(Protocol):
    def measure(self, spec: BenchmarkSpec) -> Mapping[str, object]:
        """Future timing/resources implementation; unavailable observations remain null with reasons."""
        ...
