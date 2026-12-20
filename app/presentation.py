"""Box labels and the preserved theme; no inference or source-pixel mutation."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'v2' / 'releases' / 'image_v1'
sys.path.insert(0, str(BASE))
from support import load

styles = load('image_ui_v3_existing_styles', HERE.parent / 'v2' / 'releases' / 'image_ui_v2' / 'app.py')
theme = styles.accessible_theme


def labels_for(prediction):
    """Use actual returned fields and geometry only; never invent missing text."""
    fields = prediction.fields()
    if not prediction.result.records:
        return []
    record = prediction.result.records[0]
    labels = []
    box = record.vehicle_geometry.value
    if box is not None:
        labels.append({'component': 'vehicle', 'text': fields.get('VC') or 'Vehicle',
                       'anchor': [box.x1, box.y1], 'color': [80, 210, 80]})
    quad = record.plate_geometry.value
    if quad is not None:
        text = 'Plate: ' + (fields.get('PN') or 'Unread')
        if fields.get('PC'): text += ' | ' + fields['PC'].removeprefix('PC_')
        labels.append({'component': 'plate', 'text': text,
                       'anchor': [min(p.x for p in quad.points), min(p.y for p in quad.points)], 'color': [0, 190, 255]})
    return labels


def labeled_image(prediction):
    """Copy the annotated preview and draw bounded, contrast-filled label tags."""
    import cv2
    canvas = prediction.previews['annotated'].copy()
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(.45, min(2., width / 950.))
    thickness = max(1, round(scale * 1.6))
    padding = max(3, round(5 * scale))
    for label in labels_for(prediction):
        text = label['text']
        max_width = max(1, width - 2 * padding)
        # Bound unusually long OCR outputs without changing the actual result.
        while len(text) > 1 and cv2.getTextSize(text, font, scale, thickness)[0][0] > max_width:
            text = text[:-4] + '...' if len(text) > 4 else text[:-1]
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        tag_w = min(width, tw + 2 * padding)
        tag_h = min(height, th + baseline + 2 * padding)
        x = max(0, min(width - tag_w, round(label['anchor'][0])))
        anchor_y = round(label['anchor'][1])
        y = anchor_y - tag_h - 3 if anchor_y >= tag_h + 3 else anchor_y + 3
        y = max(0, min(height - tag_h, y))
        cv2.rectangle(canvas, (x, y), (x + tag_w - 1, y + tag_h - 1), tuple(label['color']), -1)
        cv2.putText(canvas, text, (x + padding, y + padding + th), font, scale, (12, 24, 28), thickness, cv2.LINE_AA)
    return canvas
