"""Single selected image pipeline, built from the verified retained/raw arm."""
from dataclasses import replace
import hashlib
import json
import time
from types import SimpleNamespace
from cambodia_alpr.support import HERE, ROOT, V2, MANIFEST, sha, verify_assets
from cambodia_alpr.ocr_image_pipeline import OCRImagePipeline
from cambodia_alpr.results import ComponentStatus, Issue, RunMode
from cambodia_alpr.vehicle import VehiclePredictor
from cambodia_alpr import selected_policy
class ReleaseEngine(OCRImagePipeline):
    def __init__(self, device='auto'):
        manifest = verify_assets()
        tick = time.perf_counter()
        super().__init__(device, allow_cpu_fallback=device=='auto')
        checkpoint = ROOT / manifest['selected']['vehicle']['path']
        self.models.vc_model = VehiclePredictor(checkpoint, self.device)
        self.model_hashes['vehicle_detection'] = manifest['selected']['vehicle']['sha256']
        self.rule = SimpleNamespace(AssociationAdapter=lambda engine,image,code:
            selected_policy.AssociationAdapter(engine,image,code,'prefer_full'))
        self.ocr_settings = dict(self.ocr_settings, association_mode='containment')
        self.association_settings = dict(self.association_settings)
        self.association_settings['selection_rules'] = dict(self.association_settings['selection_rules'])
        self.association_settings['selection_rules']['containment'] = manifest['association']
        self.provenance = {**self.provenance, 'release_manifest_sha256':sha(MANIFEST),
            'release_engine_sha256':sha(HERE/'release_engine.py'), 'vehicle_adapter_sha256':sha(HERE/'vehicle.py'),
            'selected_association_sha256':sha(HERE/'selected_policy.py')}
        self.config_id = hashlib.sha256(json.dumps(self.provenance,sort_keys=True).encode()).hexdigest()
        self._load_svtr()
        self._sync()
        self.release_loading_ms = (time.perf_counter()-tick)*1000

    def infer(self, image, frame_id='image', previews=True, diagnostic=False):
        with self.lock:
            started = time.perf_counter()
            prediction = super().infer(image, 'T1', frame_id=frame_id, previews=previews)
            details = prediction.association_details
            details['association_latency_note'] = 'Live plate probes are included in vehicle_detection and total latency; the selected probe is reused once.'
            result = prediction.result
            stages = dict(result.global_components)
            if details.get('vehicle_ownership_review_required'):
                details['ambiguity_review_required'] = True
                issue = Issue('multiple_viable_vehicle_plate_candidates', 'Several vehicles have plausible plates. Review which vehicle owns the plate.', 'association')
                component = stages['association']
                value = replace(component.value, ambiguous=True) if component.value else None
                association = replace(component,status=ComponentStatus.PARTIAL,value=value,issues=component.issues+(issue,))
                stages['association'] = association
                result = replace(result, global_components=stages,
                    records=tuple(replace(record,association=association) for record in result.records),issues=result.issues+(issue,))
            mode = RunMode.DEVELOPMENT_DIAGNOSTIC if diagnostic else RunMode.DEPLOYMENT
            self._sync()
            times = dict(result.stage_latency_ms, end_to_end=(time.perf_counter()-started)*1000)
            result = replace(result, context=replace(result.context,mode=mode),stage_latency_ms=times)
            details['provenance'] = dict(self.provenance)
            metadata = dict(prediction.ocr_details, release_id='cambodia_image_v1',
                base_loading_ms=self.release_loading_ms, selected_additional_loading_ms=0,
                evaluation_context='development_diagnostic' if diagnostic else 'user_input_unscored')
            return replace(prediction,result=result,ocr_details=metadata)
