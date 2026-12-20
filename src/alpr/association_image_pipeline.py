"""Versioned association/UI adapter around the byte-preserved image engine.

Both modes use the same neural models and preprocessing. The experimental
selection rule is loaded from its SHA-verified research implementation. All
mutable per-inference detector state is protected by the inherited engine lock.
"""

from dataclasses import dataclass,field,replace
import hashlib
import json
from pathlib import Path
import time

from .image_pipeline import ImagePipeline,ImagePrediction,V2,file_hash,load_module
from .results import AssociationDecision,ComponentResult,ComponentStatus,Issue,Versions


CONFIG=V2/'configs/image_application_v2.json'


@dataclass
class AssociationPrediction(ImagePrediction):
    association_details:dict=field(default_factory=dict)

    def export(self):
        return {**super().export(),'schema_version':2,
                'application_version':'image_association_v2',
                'association_details':self.association_details}


class AssociationImagePipeline(ImagePipeline):
    """Same recognition engine, selectable association, explicit partial outcomes.

    `infer` accepts an HxWx3 uint8 BGR image and emits AssociationPrediction.
    Modes are current (default) and containment. No annotations are accepted.
    Multiple eligible plate candidates mean ownership requires review; this is
    a geometric ambiguity flag, never a calibrated correctness probability.
    """

    def __init__(self,device='auto',allow_cpu_fallback=True):
        self.association_settings=json.loads(CONFIG.read_text(encoding='utf-8'))
        settings=self.association_settings
        if file_hash(V2/settings['base_config'])!=settings['base_config_sha256']:
            raise ValueError('Preserved image configuration changed')
        rule=V2/settings['association_rule']
        if file_hash(rule)!=settings['association_rule_sha256']:
            raise ValueError('Evaluated association implementation changed')
        self.rule=load_module('alpr_frozen_containment_rule',rule)
        super().__init__(device,allow_cpu_fallback)
        self.provenance={'base_config_sha256':self.config_id,
            'application_config_sha256':file_hash(CONFIG),
            'implementation_sha256':file_hash(Path(__file__)),
            'association_rule_sha256':settings['association_rule_sha256']}
        self.config_id=hashlib.sha256(json.dumps(self.provenance,sort_keys=True).encode()).hexdigest()
        self._association_adapter=None

    def _detect(self,model,image):
        if self._association_adapter is not None:
            return self._association_adapter(model,image)
        return super()._detect(model,image)

    def infer(self,image,rectifier=None,frame_id='image',previews=True,*,association_mode=None):
        mode=association_mode or self.association_settings['default_association_mode']
        if mode not in self.association_settings['association_modes']:
            raise ValueError('Unknown association mode')
        # The instance is shared by Streamlit sessions. Never patch global or
        # instance methods during inference; serialize observer state instead.
        with self.lock:
            started=time.perf_counter()
            adapter=self.rule.AssociationAdapter(self,image,'A0' if mode=='current' else 'A1')
            adapter.original=super()._detect
            self._association_adapter=adapter
            try:
                prediction=super().infer(image,rectifier,frame_id,previews)
            finally:
                self._association_adapter=None
            core_ms=prediction.result.stage_latency_ms['end_to_end']
            post_started=time.perf_counter()
            details=dict(adapter.details)
            total=details.get('proposal_count',0)
            eligible=total if mode=='current' else len(details['eligible_indices'])
            selected=details['selected_index']
            rejected=bool(details['rejection_reason'])
            ambiguous=selected is not None and eligible>1
            details.update(mode=mode,selection_rule=self.association_settings['selection_rules'][mode],
                eligible_count=eligible,ambiguity_review_required=ambiguous,ownership_verified=False,
                calibrated_probability=None,configuration_id=self.config_id,provenance=dict(self.provenance),
                association_latency_note='Selection is included in plate_detection; metadata has separate timing')
            version=Versions('association',None,self.config_id,'image_association_v2')
            stages=dict(prediction.result.global_components)
            issues=[Issue('selection_policy',details['selection_rule'],'association')]
            value=None
            if selected is not None:
                value=AssociationDecision(f'plate-{selected}','vehicle-0',('vehicle-0',),ambiguous)
                status=ComponentStatus.PARTIAL if ambiguous else ComponentStatus.OK
                if ambiguous:
                    issues.append(Issue('multiple_plate_candidates',
                        f'{eligible} plate candidates remain. Verify that the selected plate belongs to the selected vehicle.',
                        'association'))
            elif rejected:
                status=ComponentStatus.REJECTED
                issues.append(Issue('no_plate_center_inside_selected_vehicle',
                    'Plate candidates were detected, but none has its center inside the selected vehicle. Vehicle recognition is retained.',
                    'association'))
                stages['plate_detection']=replace(stages['plate_detection'],status=ComponentStatus.REJECTED,
                    value=None,issues=(issues[-1],))
            elif stages['vehicle_detection'].status==ComponentStatus.ERROR or (
                    'plate_detection' in stages and stages['plate_detection'].status==ComponentStatus.ERROR):
                status=ComponentStatus.ERROR
                issues.append(Issue('association_input_error','Detection could not provide association inputs.','association'))
            elif not prediction.result.records:
                status=ComponentStatus.NOT_RUN
                issues.append(Issue('vehicle_unavailable','Association was skipped because no vehicle was selected.','association'))
            else:
                status=ComponentStatus.NO_DETECTION
                issues.append(Issue('plate_unavailable','No plate proposal was detected for the selected vehicle.','association'))
            association=ComponentResult(status=status,value=value,issues=tuple(issues),versions=version)
            stages['association']=association
            records=tuple(replace(record,association=association) for record in prediction.result.records)
            result_issues=tuple(issue for issue in prediction.result.issues
                                if not(rejected and issue.component=='plate_detection' and issue.code=='no_detection'))
            result_issues+=tuple(issues[1:])
            pictures=dict(prediction.previews)
            if previews and total:
                overlay=image.copy()
                for candidate in details['candidates']:
                    quad=self.np.int32(candidate['quad_global'])
                    color=(0,190,255) if candidate['index']==selected else (150,150,150)
                    self.cv2.polylines(overlay,[quad],True,color,2)
                    self.cv2.putText(overlay,f"{candidate['index']}: {candidate['confidence']:.3f}",
                        tuple(quad[0]),self.cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
                pictures['association_candidates']=overlay
            times=dict(prediction.result.stage_latency_ms)
            times['recognition_core']=core_ms
            times['association_metadata']=(time.perf_counter()-post_started)*1000
            self._sync()
            times['end_to_end']=(time.perf_counter()-started)*1000
            result=replace(prediction.result,records=records,global_components=stages,
                stage_latency_ms=times,issues=result_issues)
            return AssociationPrediction(result,pictures,prediction.rectifier,details)


def summarize_result(prediction):
    """Presentation semantics: available fields never imply correct recognition."""
    fields=prediction.fields()
    missing=[name for name in ('VC','PC','PN') if not fields.get(name)]
    details=prediction.association_details
    association=prediction.result.global_components['association']
    if association.status==ComponentStatus.REJECTED:
        headline='Plate association rejected'
    elif missing:
        headline='Partial result' if fields else 'No recognition result'
    elif details['ambiguity_review_required']:
        headline='Review plate ownership'
    else:
        headline='All recognition fields returned'
    return {'fields':fields,'missing_fields':missing,'headline':headline,
        'association_status':association.status.value,
        'reasons':[issue.message for issue in association.issues if issue.code!='selection_policy'],
        'ambiguous':details['ambiguity_review_required'],'ownership_verified':False}
