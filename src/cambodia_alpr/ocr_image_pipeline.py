"""Selectable, versioned OCR on the evaluated image engine; no training or labels."""
import os
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
import sys
import time

from .association_image_pipeline import AssociationImagePipeline, AssociationPrediction
from .image_pipeline import ROOT, V2, file_hash
from .results import RunMode, TextPrediction

CONFIG = V2 / 'configs/image_application_v3.json'


def configuration():
    settings = json.loads(CONFIG.read_text(encoding='utf-8'))
    frozen = V2 / settings['evaluated_freeze']
    if os.environ.get('ALPR_PRODUCTION_RUNTIME') == '1' or not frozen.exists():
        from cambodia_alpr.support import verify_assets
        verify_assets()
        return settings
    if file_hash(frozen) != settings['evaluated_freeze_sha256']:
        raise ValueError('Evaluated pipeline manifest changed')
    for item in json.loads(frozen.read_text(encoding='utf-8'))['files']:
        path = ROOT / item['path']
        if path.stat().st_size != item['bytes'] or file_hash(path) != item['sha256']:
            raise ValueError('Evaluated dependency changed: ' + item['path'])
    for item in settings['presentation_dependencies']:
        if file_hash(V2 / item['path']) != item['sha256']:
            raise ValueError('Preserved presentation helper changed: ' + item['path'])
    return settings


@dataclass
class OCRImagePrediction(AssociationPrediction):
    ocr_details: dict = field(default_factory=dict)

    def export(self):
        return {**super().export(), 'schema_version': 3,
                'application_version': 'image_ocr_v3', 'ocr_details': self.ocr_details}


class OCRImagePipeline(AssociationImagePipeline):
    """HxWx3 uint8 BGR -> partial structured prediction, with selectable OCR.

    Uses the evaluated spatial_g3/current upstream settings. Both selected models
    are immutable. T1 is loaded lazily, with loading time excluded from recognition.
    All per-call OCR state and the mutable CTC head flag use the inherited RLock.
    No annotation, expected text, correction, or calibrated probability is accepted.
    """

    def __init__(self, device='auto', allow_cpu_fallback=True):
        self.ocr_settings = configuration()
        self.active_ocr = 'original'
        self.svtr = None
        self.svtr_vocab = None
        self.svtr_loading_ms = None
        self.ocr_config_hash = file_hash(CONFIG)
        started = time.perf_counter()
        import torch
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        super().__init__(device, allow_cpu_fallback)
        self.torch.use_deterministic_algorithms(True)
        self.torch.backends.cudnn.deterministic = True
        self.provenance.update(ocr_config_sha256=self.ocr_config_hash,
                               ocr_adapter_sha256=file_hash(Path(__file__)))
        self.config_id = hashlib.sha256(json.dumps(self.provenance, sort_keys=True).encode()).hexdigest()
        self._sync()
        self.base_loading_ms = (time.perf_counter() - started) * 1000

    def _load_svtr(self):
        """Build the frozen public architecture, then load the FULL selected state.

        The saved checkpoint contains the complete network: initializing it from
        public weights again is unnecessary. No download or training code runs.
        """
        if self.svtr is not None:
            return
        started = time.perf_counter()
        import yaml
        source = V2 / self.ocr_settings['svtr_source']
        # Do not silently reuse a different installed OpenOCR implementation.
        existing = sys.modules.get('openrec')
        if existing:
            locations = list(getattr(existing, '__path__', ()))
            if not locations or any(not Path(p).resolve().is_relative_to(source.resolve()) for p in locations):
                raise RuntimeError('A different OpenOCR source is already imported')
        previous_path = list(sys.path)
        try:
            sys.path.insert(0, str(source))
            from openrec.modeling import build_model
        finally:
            sys.path[:] = previous_path
        architecture = yaml.safe_load((V2 / self.ocr_settings['svtr_architecture']).read_text(encoding='utf-8'))['Architecture']
        architecture = deepcopy(architecture)
        architecture['Decoder']['out_channels'] = [99, 95]
        network = build_model(architecture)
        torch = self.torch

        class RawCTC(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.network = net
                self.network.decoder.infer_gtc = False

            def forward(self, images):
                head = self.network.decoder.ctc_decoder
                previous = head.training
                head.training = True  # Frozen RCTC contract: return logits.
                try:
                    logits = head(self.network.encoder(images))
                finally:
                    head.training = previous
                return logits.permute(1, 0, 2)

        path = V2 / self.ocr_settings['T1_checkpoint']
        if file_hash(path) != self.ocr_settings['T1_sha256']:
            raise ValueError('Selected SVTR checkpoint changed')
        model = RawCTC(network)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model_state'], strict=True)
        chars = (source / 'tools/utils/EN_symbol_dict.txt').read_text(encoding='utf-8').splitlines()
        if len(chars) != 94:
            raise ValueError('Frozen SVTR vocabulary changed')
        model = model.to(self.device).eval()
        model.requires_grad_(False)
        self._sync()
        self.svtr, self.svtr_vocab = model, {i + 1: c for i, c in enumerate(chars)}
        self.svtr_loading_ms = (time.perf_counter() - started) * 1000

    def _read_number(self, plate, box):
        if self.active_ocr == 'original':
            return super()._read_number(plate, box)
        from PIL import Image
        x1, y1, x2, y2 = box
        crop = plate[max(0, int(y1)-4):min(149, int(y2)+4),
                     max(0, int(x1)-4):min(400, int(x2)+4)]
        if not crop.size:
            raise ValueError('Number crop is empty')
        rgb = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2RGB)
        resized = Image.fromarray(rgb).resize((128, 32), Image.Resampling.BICUBIC)
        tensor = self.torch.from_numpy(self.np.asarray(resized).copy()).permute(2, 0, 1).float()/127.5-1
        ids = self.svtr(tensor.unsqueeze(0).to(self.device)).argmax(2)[:, 0].tolist()
        text, previous = [], None
        for index in ids:
            if index and index != previous:
                text.append(self.svtr_vocab[index])
            previous = index
        return ''.join(text), crop

    def infer(self, image, ocr='original', frame_id='image', previews=True):
        if ocr not in self.ocr_settings['ocr_options']:
            raise ValueError('Choose original or T1 OCR')
        with self.lock:
            if ocr == 'T1':
                self._load_svtr()
            self.active_ocr = ocr
            self.model_hashes['ocr'] = self.ocr_settings['original_OCR_sha256'] if ocr == 'original' else self.ocr_settings['T1_sha256']
            self._sync()
            started = time.perf_counter()
            try:
                prediction = super().infer(image, self.ocr_settings['rectifier'], frame_id, previews,
                                           association_mode=self.ocr_settings['association_mode'])
                records = []
                for record in prediction.result.records:
                    pn = record.plate_number
                    if ocr == 'T1':
                        value = TextPrediction(pn.value.text, self.ocr_settings['T1_vocabulary_sha256'],
                                               'svtrv2_t_ctc_greedy_v1') if pn.value else None
                        versions = replace(pn.versions, implementation_version='image_svtrv2_t_v1') if pn.versions else None
                        pn = replace(pn, value=value, versions=versions)
                    records.append(replace(record, plate_number=pn))
                stages = dict(prediction.result.global_components)
                if records:
                    stages['ocr'] = records[0].plate_number
                context = replace(prediction.result.context, mode=RunMode.DEVELOPMENT_DIAGNOSTIC)
                times = dict(prediction.result.stage_latency_ms)
                times['preserved_engine_end_to_end'] = times['end_to_end']
                self._sync()
                times['end_to_end'] = (time.perf_counter()-started)*1000
                result = replace(prediction.result, records=tuple(records), global_components=stages,
                                 context=context, stage_latency_ms=times)
                details = {'selected': ocr, 'label': self.ocr_settings['ocr_options'][ocr],
                           'model_sha256': self.model_hashes['ocr'], 'config_sha256': self.ocr_config_hash,
                           'adapter_sha256': self.provenance['ocr_adapter_sha256'],
                           'base_loading_ms': self.base_loading_ms,
                           'selected_additional_loading_ms': self.svtr_loading_ms if ocr == 'T1' else 0,
                           'recognition_latency_excludes': ['model_loading', 'file_read', 'decode', 'UI_render'],
                           'calibrated_probability': None, 'evaluation_context': 'development_diagnostic'}
                return OCRImagePrediction(result, prediction.previews, prediction.rectifier,
                                          prediction.association_details, details)
            finally:
                self.active_ocr = 'original'
                self.model_hashes['ocr'] = self.ocr_settings['original_OCR_sha256']
