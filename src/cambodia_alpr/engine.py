"""Consolidated Cambodian ALPR engine — delegates to proven ReleaseEngine V2.

This engine inherits from the original ReleaseEngine implementation recovered
from the project's verified V2 source, which has been validated against real
Cambodian vehicle images using the six selected checkpoints and the .venv Python environment.

No model architectures, weights or inference algorithms are modified.
GPU auto-selection and CPU fallback are handled by the parent ReleaseEngine.
"""

import sys
from pathlib import Path

# Determine project root relative to this source file
# engine.py is at src/cambodia_alpr/engine.py -> root is ../.. i.e. project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_RELEASES = PROJECT_ROOT / 'v2' / 'releases' / 'image_v1'
V2_SRC = PROJECT_ROOT / 'v2' / 'src'

if str(V2_RELEASES) not in sys.path:
    sys.path.insert(0, str(V2_RELEASES))
if str(V2_SRC) not in sys.path:
    sys.path.insert(0, str(V2_SRC))

from engine import ReleaseEngine  # proven V2 implementation


class ModelsProxy(dict):
    def __init__(self, legacy_models):
        self._legacy_models = legacy_models
        key_map = {
            "vehicle": "vc_model",
            "plate": "plate_model",
            "corner": "pn_locator_model",
            "pn_region": "pn_locator_model",
            "pc_category": "pc_model",
            "ocr": "pn_model",
        }
        for k, v in key_map.items():
            val = getattr(self._legacy_models, v, None)
            self[k] = val
    def __getattr__(self, name):
        # Only delegate attributes that aren't in our dict keys
        if name in self:
            return self[name]
        # Don't delegate dict methods like keys(), values(), items()
        if name in ('keys', 'values', 'items', 'get', 'pop', 'update', 'clear'):
            raise AttributeError(f"'{name}'")
        return getattr(self._legacy_models, name)


class ConsolidatedEngine(ReleaseEngine):
    """Restored Cambodian ALPR pipeline.

    Loads exactly six selected models and reproduces the original inference
    order: vehicle detect → plate detect → corner rectify → PN region → PC
    classify → OCR decode → structured result.

    All geometric, association, and OCR preprocessing mirrors the original
    ReleaseEngine implementation recovered from D:/model_consolidated_consolidated source code.
    GPU auto-selection and CPU fallback are inherited from ReleaseEngine.
    """

    def __init__(self, device='auto'):
        from .provision import provision_models
        if not provision_models():
            raise RuntimeError("Model checkpoint provisioning and SHA-256 verification failed.")
        super().__init__(device=device)
        self.models = ModelsProxy(self.models)

    def infer(self, image, frame_id='image', previews=True, diagnostic=False):
        """Run full end-to-end inference via parent ReleaseEngine and wrap result."""
        prediction = super().infer(image, frame_id=frame_id, previews=previews, diagnostic=diagnostic)
        return PredictionResult(prediction)


# === PredictionResult wrapper matching app.py / presentation.py contract ===

class PredictionResult:
    """Wrapper returned by ConsolidatedEngine.infer(), compatible with app.py /
    presentation.py expectations.

    Has:
    - .fields() -> dict {VC, PC, PN}
    - .records -> list [VehiclePlateRecord]
    - .result -> InferenceResult dataclass
    - .previews -> dict {'annotated': np_array, 'plate': np_array}
    - .association_details -> dict
    - .export() -> dict for JSON/CSV export
    """

    __slots__ = ('_prediction',)

    def __init__(self, prediction):
        self._prediction = prediction

    def fields(self):
        return self._prediction.fields()

    @property
    def records(self):
        """Compatibility with app.py / presentation.py expecting a list of records."""
        return [self._prediction.result.records[0]] if self._prediction.result.records else []

    @property
    def result(self):
        return self._prediction.result

    @property
    def previews(self):
        return self._prediction.previews

    @property
    def association_details(self):
        return getattr(self._prediction, 'association_details', {})

    def export(self):
        from .results import InferenceResult
        r = self._prediction.result
        return {
            'VC': self._prediction.fields().get('VC'),
            'PC': self._prediction.fields().get('PC'),
            'PN': self._prediction.fields().get('PN'),
            'actual_device': r.actual_device,
            'stage_latency_ms': r.stage_latency_ms,
            'device_fallback_reason': r.device_fallback_reason,
            'source_image_sha256': self._prediction.fields().get('frame_id', ''),
            'application_version': 'cambodia_alpr_v2',
        }


# === Factory ===

def create_engine(device="auto"):
    """Factory function — returns a ready-to-run ConsolidatedEngine
    delegating to the proven ReleaseEngine V2 implementation."""
    return ConsolidatedEngine(device=device)
