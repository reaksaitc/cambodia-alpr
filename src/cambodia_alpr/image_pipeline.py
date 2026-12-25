"""Image recognition with versioned models and structured partial results."""

from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from .results import (AssociationDecision, Box, ComponentResult, ComponentStatus, Confidence,
                      GeometryOrigin, InferenceResult, Issue, LabelPrediction, Point, Quad,
                      RunContext, RunMode, TextPrediction, VehiclePlateRecord, Versions)

ROOT = Path(os.environ["ALPR_ASSET_ROOT"]).resolve()
V2 = ROOT / 'v2'
CONFIG = V2 / 'configs/image_application_v1.json'
FREEZE = V2 / 'experiments/phase4e/frozen_comparison.json'
FREEZE_SHA = 'd70a1c383aa801deeb603b022407213ce674865f5b888a2d59176f3a08e98a93'


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class ImagePrediction:
    result: InferenceResult
    previews: dict
    rectifier: str

    def export(self):
        return {'schema_version': 1, 'rectifier': self.rectifier, **asdict(self.result)}

    def fields(self):
        if not self.result.records:
            return {}
        record = self.result.records[0]
        values = {}
        for key, component in [('VC', record.vehicle_category), ('PC', record.plate_category), ('PN', record.plate_number)]:
            if component.value is not None:
                values[key] = component.value.text if key == 'PN' else component.value.label
        if record.plate_category.confidence is not None:
            values['PC_confidence'] = round(record.plate_category.confidence.raw_score, 3)
        return values


class ImagePipeline:
    """One selected vehicle/plate per image, with independent PC and OCR outcomes."""

    def __init__(self, device='auto', allow_cpu_fallback=True):
        self.config = json.loads(CONFIG.read_text(encoding='utf-8'))
        self.config_id = file_hash(CONFIG)
        if file_hash(FREEZE) != FREEZE_SHA:
            raise ValueError('Frozen comparison manifest changed')
        frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
        self.assets = {item['path']: item['sha256'] for item in frozen['assets']}
        for relative, digest in self.assets.items():
            if file_hash(ROOT / relative) != digest:
                raise ValueError(f'Frozen asset changed: {relative}')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
        os.environ.setdefault('YOLO_OFFLINE', 'true')
        if 'YOLO_CONFIG_DIR' not in os.environ:
            cache = V2 / 'experiments/image_app_v1/runtime'
            cache.mkdir(parents=True, exist_ok=True)
            os.environ['YOLO_CONFIG_DIR'] = str(cache / 'yolo')
            os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))
        import cv2
        import numpy as np
        import torch

        self.cv2, self.np, self.torch = cv2, np, torch
        if device not in ('auto', 'cpu', 'cuda:0'):
            raise ValueError('Choose auto, cpu or cuda:0')
        self.requested_device = device
        self.device_fallback_reason = None
        self.device = 'cpu'
        if device != 'cpu':
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA is unavailable')
                probe = torch.ones(1, device='cuda:0') + 1
                torch.cuda.synchronize()
                if probe.item() != 2:
                    raise RuntimeError('CUDA arithmetic verification failed')
                self.device = 'cuda:0'
            except RuntimeError as exc:
                if not allow_cpu_fallback:
                    raise
                self.device_fallback_reason = str(exc)
        torch.set_num_threads(self.config['torch_threads'])
        cv2.setNumThreads(self.config['opencv_threads'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.lock = threading.RLock()
        started = time.perf_counter()
        self.legacy = load_module('v2_image_legacy_' + uuid.uuid4().hex, ROOT / 'pipeline_without_dir.py')
        self.legacy.DEVICE = torch.device(self.device)
        self.models = self.legacy.PlateRecognitionPipeline()
        sys.path[:0] = [str(V2 / 'experiments/g3_corner_v1/code'), str(V2 / 'scripts/phase4b')]
        self.geometry = load_module('v2_image_geometry', V2 / 'experiments/g3_corner_v1/code/geometry.py')
        self.transforms = load_module('v2_image_transforms', V2 / 'scripts/phase4b/geometry_ops.py')
        self.corner_models = {}
        self.model_hashes = {'vehicle_detection': self.assets['vc2.pt'], 'plate_detection': self.assets['plate.pt'],
                             'number_region': self.assets['pn_bbx.pt'], 'ocr': self.assets['pn_crnn_best.pt'],
                             'plate_category': self.assets['pc_resnet18_v21_best.pt']}
        for key, setting in [('frozen_g3', 'frozen_registry'), ('spatial_g3', 'spatial_registry')]:
            registry = json.loads((V2 / self.config[setting]).read_text(encoding='utf-8'))
            checkpoint, config = V2 / registry['checkpoint'], V2 / registry['config']
            if file_hash(checkpoint) != registry['sha256'] or file_hash(config) != registry['config_sha256']:
                raise ValueError(f'Corner checkpoint/config changed for {key}')
            architecture = V2 / registry['architecture_module']
            expected = registry.get('architecture_sha256', self.assets.get(architecture.relative_to(ROOT).as_posix()))
            if expected is None or file_hash(architecture) != expected:
                raise ValueError(f'Corner architecture changed for {key}')
            factory = load_module('v2_image_' + key, architecture)
            settings = json.loads(config.read_text(encoding='utf-8'))
            model = factory.CornerNet(settings).to(self.device)
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model_state'], strict=True)
            self.corner_models[key] = (model.eval(), settings)
            self.model_hashes[key] = registry['sha256']
        self._sync()
        self.loading_ms = (time.perf_counter() - started) * 1000

    def _sync(self):
        if self.device == 'cuda:0':
            self.torch.cuda.synchronize()

    def _detect(self, model, image):
        return model.predict(image, verbose=False, device=self.device)[0]

    def _corners(self, image, proposal, rectifier):
        model, config = self.corner_models[rectifier]
        crop, transform = self.transforms.make_crop(image, proposal)
        rgb = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2RGB)
        value = self.torch.from_numpy(self.np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.
        mean = self.torch.tensor(config['normalization_mean_rgb'])[:, None, None]
        std = self.torch.tensor(config['normalization_std_rgb'])[:, None, None]
        normalized = (value - mean) / std
        coordinates = model(normalized.unsqueeze(0).to(self.device))[0].cpu().numpy()
        return self.geometry.decode_original(coordinates, transform)

    def _rectify(self, image, vehicle_crop, window, proposal, rectifier):
        if rectifier == 'g1':
            local = proposal - window[:2]
            pixels, matrix = self.legacy.perspective_correct(vehicle_crop, local)
            quad = self.legacy.order_points(local) + window[:2]
            return pixels, quad, matrix
        quad = self._corners(image, proposal, rectifier)
        if not self.geometry.prediction_valid(quad):
            raise ValueError('Predicted plate geometry is invalid')
        destination = self.np.array([[0, 0], [399, 0], [399, 148], [0, 148]], self.np.float32)
        local = quad - window[:2]
        matrix = self.cv2.getPerspectiveTransform(local.astype(self.np.float32), destination)
        if not self.np.isfinite(matrix).all() or self.np.linalg.cond(matrix) > 1e10:
            raise ValueError('Plate homography is ill-conditioned')
        residual = self.transforms.project(local, matrix) - destination
        if abs(residual).max() > .05:
            raise ValueError('Plate homography residual exceeds the recorded limit')
        return self.cv2.warpPerspective(vehicle_crop, matrix, (400, 149)), quad, matrix

    def _read_number(self, plate, box):
        x1, y1, x2, y2 = box
        crop = plate[max(0, int(y1)-4):min(149, int(y2)+4), max(0, int(x1)-4):min(400, int(x2)+4)]
        if not crop.size:
            raise ValueError('Number crop is empty')
        enhanced = self.legacy.enhance_crop(crop)
        tensor = self.legacy.preprocess_pn_crop(enhanced).to(self.device)
        logits = self.models.pn_model(tensor)
        return self.legacy.greedy_decode(logits, self.models.pn_idx_to_char)[0], enhanced

    def _classify(self, plate, box):
        x1, y1, x2, y2 = box
        masked = plate.copy()
        low = (int(self.np.clip(self.np.floor(x1), 0, 399)), int(self.np.clip(self.np.floor(y1), 0, 148)))
        high = (int(self.np.clip(self.np.ceil(x2), 0, 399)), int(self.np.clip(self.np.ceil(y2), 0, 148)))
        self.cv2.rectangle(masked, low, high, (255, 255, 255), thickness=-1)
        tensor = self.legacy.preprocess_pc_plate(masked, self.models.pc_transform).to(self.device)
        probability, index = self.torch.softmax(self.models.pc_model(tensor), dim=1).max(1)
        label = self.models.pc_class_list[int(index.item())]
        return label, int(index.item()), float(probability.item()), masked

    def infer(self, image, rectifier=None, frame_id='image', previews=True):
        if (not isinstance(image, self.np.ndarray) or image.dtype != self.np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or min(image.shape[:2]) < 1):
            raise ValueError('Provide a nonempty H x W x 3 uint8 BGR image')
        if image.shape[0] * image.shape[1] > self.config['max_decoded_pixels']:
            raise ValueError('Decoded image exceeds the configured pixel limit')
        rectifier = rectifier or self.config['default_rectifier']
        if rectifier not in self.config['rectifier_labels']:
            raise ValueError('Unknown rectifier')
        with self.lock, self.torch.inference_mode():
            return self._infer(image, rectifier, frame_id, previews)

    def _infer(self, image, rectifier, frame_id, previews):
        stages, times, issues, pictures = {}, {}, [], {}
        record = VehiclePlateRecord('record-0')
        started = time.perf_counter()

        def measure(name, function, *args):
            self._sync()
            start = time.perf_counter()
            model_id = self.model_hashes.get(name)
            if name == 'rectification':
                model_id = self.assets['plate.pt'] if rectifier == 'g1' else self.model_hashes[rectifier]
            versions = Versions(name, model_id, self.config_id, 'image_pipeline_v1')
            try:
                value = function(*args)
                outcome = ComponentResult(status=ComponentStatus.OK, value='completed', versions=versions)
            except Exception as exc:
                issue = Issue('component_exception', str(exc), name)
                issues.append(issue)
                outcome = ComponentResult(status=ComponentStatus.ERROR, issues=(issue,), versions=versions)
                value = None
            self._sync()
            times[name] = (time.perf_counter() - start) * 1000
            stages[name] = replace(outcome, latency_ms=times[name])
            return value

        def missing(name, message):
            issue = Issue('no_detection', message, name)
            issues.append(issue)
            stages[name] = replace(stages[name], status=ComponentStatus.NO_DETECTION, value=None, issues=(issue,))

        def finish():
            self._sync()
            times['end_to_end'] = (time.perf_counter() - started) * 1000
            for name in ('vehicle_detection', 'plate_detection', 'rectification', 'number_region', 'plate_category', 'ocr'):
                if name not in stages:
                    stages[name] = ComponentResult(issues=(Issue('upstream_input_unavailable', 'Required upstream input is unavailable', name),))
            output_record = record
            for field, stage in [('plate_geometry', 'rectification'), ('plate_category', 'plate_category'), ('plate_number', 'ocr')]:
                if getattr(output_record, field).value is None:
                    output_record = replace(output_record, **{field: replace(stages[stage], value=None)})
            context = RunContext(uuid.uuid4().hex, RunMode.DEPLOYMENT, self.config_id, self.requested_device)
            populated = record.vehicle_category.value is not None
            result = InferenceResult(frame_id, context, (output_record,) if populated else (), stages, times,
                                     self.device, self.device_fallback_reason, tuple(issues))
            prediction = ImagePrediction(result, pictures if previews else {}, rectifier)
            if previews:
                prediction.previews['annotated'] = self._overlay(image, record)
            return prediction

        detected = measure('vehicle_detection', self._detect, self.models.vc_model, image)
        if detected is None:
            return finish()
        if not len(detected.boxes):
            missing('vehicle_detection', 'No vehicle detected')
            return finish()
        index = int(detected.boxes.conf.argmax().item())
        box = detected.boxes.xyxy[index].cpu().numpy()
        label_index = int(detected.boxes.cls[index].item())
        category = detected.names[label_index]
        score = Confidence(float(detected.boxes.conf[index].item()), 'detector_score')
        vehicle_box = Box(frame_id, *map(float, box))
        record = replace(record, vehicle_id='vehicle-0',
                         vehicle_geometry=replace(stages['vehicle_detection'], value=vehicle_box),
                         vehicle_category=replace(stages['vehicle_detection'], value=LabelPrediction(category, label_index), confidence=score))
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2-x1)*.10, (y2-y1)*.10
        window = [max(0, int(x1-pad_x)), max(0, int(y1-pad_y)), min(image.shape[1], int(x2+pad_x)), min(image.shape[0], int(y2+pad_y))]
        crop = image[window[1]:window[3], window[0]:window[2]]
        plates = measure('plate_detection', self._detect, self.models.plate_model, crop)
        if plates is None:
            return finish()
        if plates.obb is None or not len(plates.obb):
            missing('plate_detection', 'No plate detected')
            return finish()
        index = int(plates.obb.conf.argmax().item())
        proposal = plates.obb.xyxyxyxy[index].cpu().numpy().reshape(4, 2) + window[:2]
        score = Confidence(float(plates.obb.conf[index].item()), 'plate_proposal_detector_score')
        proposal_geometry = Quad(frame_id, tuple(Point(float(x), float(y)) for x, y in self.legacy.order_points(proposal)), GeometryOrigin.ORIENTED_BOX)
        stages['plate_proposal'] = replace(stages['plate_detection'], value=proposal_geometry, confidence=score)
        record = replace(record, association=ComponentResult(status=ComponentStatus.OK,
                         value=AssociationDecision('plate-0', 'vehicle-0', ('vehicle-0',)),
                         issues=(Issue('selection_policy', self.config['association_policy'], 'association'),)))
        rectified = measure('rectification', self._rectify, image, crop, window, proposal, rectifier)
        if rectified is None:
            return finish()
        plate, quad, matrix = rectified
        origin = GeometryOrigin.ORIENTED_BOX if rectifier == 'g1' else GeometryOrigin.PREDICTED_CORNERS
        geometry = Quad(frame_id, tuple(Point(float(x), float(y)) for x, y in quad), origin)
        record = replace(record, plate_geometry=replace(stages['rectification'], value=geometry, confidence=score))
        pictures['plate'] = plate
        number = measure('number_region', self._detect, self.models.pn_locator_model, plate)
        if number is None:
            return finish()
        if not len(number.boxes):
            missing('number_region', 'No PN region detected')
            return finish()
        index = int(number.boxes.conf.argmax().item())
        number_box = number.boxes.xyxy[index].cpu().numpy()
        number_score = Confidence(float(number.boxes.conf[index].item()), 'number_region_detector_score')
        stages['number_geometry'] = replace(stages['number_region'], value=Box(frame_id + '/plate', *map(float, number_box)), confidence=number_score)
        category_result = measure('plate_category', self._classify, plate, number_box)
        if category_result is not None:
            pc, class_index, probability, masked = category_result
            record = replace(record, plate_category=replace(stages['plate_category'], value=LabelPrediction(pc, class_index),
                             confidence=Confidence(probability, 'uncalibrated_softmax')))
            pictures['masked_plate'] = masked
        text_result = measure('ocr', self._read_number, plate, number_box)
        if text_result is not None:
            text, number_crop = text_result
            component = replace(stages['ocr'], value=TextPrediction(text, self.assets['pn_ocr.json'], 'ctc_greedy_v1'))
            if not text:
                issue = Issue('empty_text', 'OCR returned an empty sequence', 'ocr')
                component = replace(component, status=ComponentStatus.PARTIAL, issues=(issue,))
                issues.append(issue)
            record = replace(record, plate_number=component)
            pictures['number'] = number_crop
        return finish()

    def _overlay(self, image, record):
        result = image.copy()
        box = record.vehicle_geometry.value
        if box is not None:
            self.cv2.rectangle(result, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), (80, 210, 80), 2)
        geometry = record.plate_geometry.value
        if geometry is not None:
            polygon = self.np.array([[p.x, p.y] for p in geometry.points], dtype=self.np.int32)
            self.cv2.polylines(result, [polygon], True, (0, 190, 255), 2)
        return result
