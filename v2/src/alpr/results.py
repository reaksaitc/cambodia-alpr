"""Typed contracts, provenance and partial results; no recognition algorithms."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, Generic, Mapping, TypeVar

T = TypeVar("T")


class ComponentStatus(str, Enum):
    NOT_RUN = "not_run"
    OK = "ok"
    PARTIAL = "partial"
    NO_DETECTION = "no_detection"
    REJECTED = "rejected"
    UNSUPPORTED = "unsupported"
    ERROR = "error"


class RunMode(str, Enum):
    DEPLOYMENT = "deployment"
    DEVELOPMENT_DIAGNOSTIC = "development_diagnostic"
    ORACLE_DIAGNOSTIC = "oracle_diagnostic"


class GeometryOrigin(str, Enum):
    ORIENTED_BOX = "oriented_box"
    PREDICTED_CORNERS = "predicted_corners"
    ANNOTATION_ORACLE = "annotation_oracle"


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    component: str | None = None


@dataclass(frozen=True)
class Versions:
    component: str
    model_id: str | None
    config_id: str
    implementation_version: str


@dataclass(frozen=True)
class CalibrationReference:
    artifact_sha256: str
    fit_manifest_sha256: str
    method: str
    model_id: str

    def __post_init__(self):
        if not all((self.artifact_sha256, self.fit_manifest_sha256, self.method, self.model_id)):
            raise ValueError("Calibration requires artifact, fit-data, method and model provenance")


@dataclass(frozen=True)
class Confidence:
    raw_score: float | None = None
    raw_score_kind: str | None = None
    calibrated_probability: float | None = None
    calibration: CalibrationReference | None = None

    def __post_init__(self):
        if self.raw_score is not None and (not math.isfinite(self.raw_score) or not self.raw_score_kind):
            raise ValueError("Raw scores require finite values and explicit score semantics")
        if self.calibrated_probability is not None:
            if self.calibration is None or not 0 <= self.calibrated_probability <= 1:
                raise ValueError("Calibrated probability requires fitted-artifact provenance and [0,1] bounds")


@dataclass(frozen=True)
class ComponentResult(Generic[T]):
    status: ComponentStatus = ComponentStatus.NOT_RUN
    value: T | None = None
    confidence: Confidence | None = None
    issues: tuple[Issue, ...] = ()
    latency_ms: float | None = None
    versions: Versions | None = None

    def __post_init__(self):
        if self.status == ComponentStatus.OK and self.value is None:
            raise ValueError("An OK component must carry a value; an empty detection tuple is permitted")
        if self.latency_ms is not None and (not math.isfinite(self.latency_ms) or self.latency_ms < 0):
            raise ValueError("Latency must be a nonnegative measured duration or None")


@dataclass(frozen=True)
class Point:
    x: float
    y: float

    def __post_init__(self):
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError("Coordinates must be finite")


@dataclass(frozen=True)
class Box:
    """Pixel XYXY in frame_id, x right/y down; no implicit clipping or conversion."""
    frame_id: str
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x1,self.y1,self.x2,self.y2)) or self.x2<=self.x1 or self.y2<=self.y1:
            raise ValueError("Box must have finite positive extents")


@dataclass(frozen=True)
class Quad:
    """TL,TR,BR,BL in documented upright reading orientation; no ordering algorithm."""
    frame_id: str
    points: tuple[Point, Point, Point, Point]
    origin: GeometryOrigin

    def __post_init__(self):
        if len(self.points) != 4:
            raise ValueError("Quad requires four explicitly ordered points")


@dataclass(frozen=True)
class ImageFrame:
    """Adapter must validate pixels as HxWx3 uint8 BGR; no implicit resize or copy."""
    frame_id: str
    width: int
    height: int
    pixels: Any = field(repr=False, compare=False)
    pixel_format: str = "BGR_UINT8"


@dataclass(frozen=True)
class Transform:
    transform_id: str
    source_frame_id: str
    destination_frame_id: str
    matrix: tuple[tuple[float,float,float],tuple[float,float,float],tuple[float,float,float]]


@dataclass(frozen=True)
class LabelPrediction:
    label: str
    class_index: int | None = None


@dataclass(frozen=True)
class VehicleDetection:
    detection_id: str
    box: Box
    category: LabelPrediction
    confidence: Confidence | None = None


@dataclass(frozen=True)
class PlateProposal:
    proposal_id: str
    geometry: Box | Quad
    confidence: Confidence | None = None
    vehicle_hint_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RectifiedPlate:
    plate_id: str
    image: ImageFrame
    source_quad: Quad
    transform: Transform


@dataclass(frozen=True)
class RecognitionInput:
    plate: RectifiedPlate
    number_region: Box | Quad | None = None
    preprocessing_id: str | None = None


@dataclass(frozen=True)
class TextPrediction:
    text: str
    vocabulary_id: str
    decoding_id: str


@dataclass(frozen=True)
class AssociationDecision:
    proposal_id: str
    vehicle_id: str | None
    candidate_vehicle_ids: tuple[str, ...] = ()
    ambiguous: bool = False


@dataclass(frozen=True)
class QualityAssessment:
    measurements: Mapping[str, float]
    flags: tuple[str, ...] = ()
    readability: str | None = None


@dataclass(frozen=True)
class RunContext:
    run_id: str
    mode: RunMode
    config_id: str
    requested_device: str = "auto"


@dataclass(frozen=True)
class VehiclePlateRecord:
    record_id: str
    vehicle_id: str | None = None
    vehicle_geometry: ComponentResult[Box] = field(default_factory=ComponentResult)
    vehicle_category: ComponentResult[LabelPrediction] = field(default_factory=ComponentResult)
    plate_geometry: ComponentResult[Quad] = field(default_factory=ComponentResult)
    association: ComponentResult[AssociationDecision] = field(default_factory=ComponentResult)
    plate_category: ComponentResult[LabelPrediction] = field(default_factory=ComponentResult)
    plate_number: ComponentResult[TextPrediction] = field(default_factory=ComponentResult)
    quality: ComponentResult[QualityAssessment] = field(default_factory=ComponentResult)
    reliability: ComponentResult[Confidence] = field(default_factory=ComponentResult)
    issues: tuple[Issue, ...] = ()


def _contains_annotation_geometry(value):
    if isinstance(value, Quad) and value.origin == GeometryOrigin.ANNOTATION_ORACLE:
        return True
    if is_dataclass(value):
        return any(_contains_annotation_geometry(getattr(value,f.name)) for f in fields(value))
    if isinstance(value, Mapping):
        return any(_contains_annotation_geometry(v) for v in value.values())
    if isinstance(value, (tuple,list)):
        return any(_contains_annotation_geometry(v) for v in value)
    return False


@dataclass(frozen=True)
class InferenceResult:
    frame_id: str
    context: RunContext
    records: tuple[VehiclePlateRecord, ...] = ()
    global_components: Mapping[str, ComponentResult[Any]] = field(default_factory=dict)
    stage_latency_ms: Mapping[str, float | None] = field(default_factory=dict)
    actual_device: str | None = None
    device_fallback_reason: str | None = None
    issues: tuple[Issue, ...] = ()

    def __post_init__(self):
        if self.context.mode != RunMode.ORACLE_DIAGNOSTIC and (
            _contains_annotation_geometry(self.records) or _contains_annotation_geometry(self.global_components)
        ):
            raise ValueError("Annotation geometry is permitted only in explicitly labeled oracle diagnostics")
