"""Inference-only port of the verified YOLO26 one2many/shape recovery route.

Numerical order, native NMS and inverse transforms follow the frozen experiment.
Device is parameterized for CPU fallback; no optimizer, annotations or training loss.
"""
from cambodia_alpr.support import V2, load
from pathlib import Path
import ultralytics

ORDER = ['Bus', 'FamilyCar', 'Motorcycle', 'TukTuk', 'VanMiniBus']


class VehiclePredictor:
    def __init__(self, checkpoint, device):
        import torch
        from ultralytics.nn.tasks import DetectionModel
        self.device = device
        ultralytics_pkg_dir = Path(ultralytics.__file__).resolve().parent
        yaml_path = ultralytics_pkg_dir / 'cfg' / 'models' / '26' / 'yolo26n.yaml'
        model = DetectionModel(str(yaml_path), ch=3, nc=5, verbose=False)
        model = model.to(device).float()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model_state'], strict=True)
        model.names = dict(enumerate(ORDER))
        model.end2end = False
        model.eval().requires_grad_(False)
        self.model = model
        self.reader = load('release_square_letterbox', V2/'experiments/vehicle_reader_preflight_v1/reader.py')
        self.last_boxes, self.last_recovery = [], {}

    def _detect(self, image):
        import numpy as np
        import torch
        import torchvision  # Use the same installed native NMS backend.
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes
        model = self.model
        if model.end2end or model.model[-1].end2end or model.model[-1].xyxy:
            raise ValueError('Expected the frozen one2many XYWH route')
        canvas = LetterBox(new_shape=(640,640), auto=True, stride=int(model.stride.max()))(image=image)
        value = torch.from_numpy(np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1))).float().unsqueeze(0).to(self.device)/255.
        with torch.inference_mode():
            prediction = model(value)
        prediction = prediction[0] if isinstance(prediction, tuple) else prediction
        if prediction.ndim != 3 or prediction.shape[0] != 1 or prediction.shape[1] != 9:
            raise ValueError('Unexpected native vehicle output')
        boxes = non_max_suppression(prediction.clone(), conf_thres=.25, iou_thres=.7, agnostic=False,
            multi_label=False, max_det=300, nc=5, labels=(), rotated=False, end2end=False)[0].clone()
        boxes[:,:4] = scale_boxes(canvas.shape[:2], boxes[:,:4], image.shape)
        return boxes.detach().cpu().tolist()

    def predict(self, image, verbose=False, device='cuda:0', **kwargs):
        import numpy as np
        import torch
        from ultralytics.engine.results import Results
        if device != self.device or kwargs:
            raise ValueError('Unexpected vehicle inference settings')
        boxes = self._detect(image)
        triggered = not len(boxes)
        if triggered:
            canvas, matrix, _ = self.reader.letterbox(image, size=640, padding_value=114, scale_up=True)
            values = np.asarray(self._detect(canvas), dtype=np.float64).reshape(-1,6).copy()
            if len(values):
                values[:,[0,2]] = (values[:,[0,2]]-matrix[0,2])/matrix[0,0]
                values[:,[1,3]] = (values[:,[1,3]]-matrix[1,2])/matrix[1,1]
                values[:,[0,2]] = values[:,[0,2]].clip(0,image.shape[1])
                values[:,[1,3]] = values[:,[1,3]].clip(0,image.shape[0])
            boxes = values.tolist()
        self.last_boxes = boxes
        self.last_recovery = {'triggered':triggered, 'selected_route':'square' if triggered else 'rectangular',
                              'ground_truth_used':False, 'final_proposals':len(boxes)}
        return [Results(orig_img=image, path='release_upload', names=self.model.names,
                        boxes=torch.tensor(boxes,dtype=torch.float32).reshape(-1,6))]
