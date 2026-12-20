"""Dependency-injection surface only. V2 inference is deliberately not implemented."""
from dataclasses import dataclass
from .association import VehiclePlateAssociator
from .classification import PlateCategoryClassifier
from .detection import VehicleDetector
from .geometry import CornerEstimator, PlateRectifier
from .ocr import NumberRegionLocalizer, PlateNumberRecognizer
from .plate_localization import PlateLocalizer
from .quality import ImageQualityAssessor
from .reliability import CorrectnessEstimator, RecognitionPolicy
from .results import ImageFrame, InferenceResult, RunContext


@dataclass(frozen=True)
class PipelineComponents:
    vehicle_detector: VehicleDetector | None = None
    plate_localizer: PlateLocalizer | None = None
    corner_estimator: CornerEstimator | None = None
    rectifier: PlateRectifier | None = None
    associator: VehiclePlateAssociator | None = None
    number_localizer: NumberRegionLocalizer | None = None
    number_recognizer: PlateNumberRecognizer | None = None
    category_classifier: PlateCategoryClassifier | None = None
    quality_assessor: ImageQualityAssessor | None = None
    correctness_estimator: CorrectnessEstimator | None = None
    recognition_policy: RecognitionPolicy | None = None


class V2Pipeline:
    def __init__(self, components: PipelineComponents | None = None):
        self.components = components or PipelineComponents()

    def infer(self, frame: ImageFrame, context: RunContext) -> InferenceResult:
        raise NotImplementedError("Phase 3 foundation only: V2 inference requires separate authorization")
