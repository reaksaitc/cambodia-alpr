"""Image-only Cambodian ALPR release. Uploads and predictions stay in memory."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Use project-relative paths from the workspace root
BASE = HERE.parent / 'v2' / 'releases' / 'image_v1'
sys.path.insert(0, str(BASE))
SRC = HERE.parent / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from support import load, ROOT, V2, read, sha

# Bridge: Streamlit secrets support for MODEL_DOWNLOAD_BASE_URL.
# Existing environment variables take precedence.
if not __import__("os").environ.get("MODEL_DOWNLOAD_BASE_URL"):
    try:
        import streamlit as st
        secret_url = st.secrets.get("MODEL_DOWNLOAD_BASE_URL") if hasattr(st, "secrets") else None
        if secret_url:
            import os
            os.environ["MODEL_DOWNLOAD_BASE_URL"] = str(secret_url)
    except Exception:
        pass


def decode(payload):
    import cv2
    import numpy as np
    from PIL import Image, UnidentifiedImageError
    if not payload or len(payload) > 20 * 1024 ** 2:
        raise ValueError('Choose an image smaller than 20 MiB.')
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValueError('Please choose a JPG, PNG or WebP image.')
            if image.width * image.height > 24_000_000:
                raise ValueError('Choose an image with at most 24 million pixels.')
            image.verify()
        pixels = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ImportError, UnidentifiedImageError, Image.DecompressionBombError, cv2.error) as exc:
        raise ValueError('This image could not be opened. Try another JPG, PNG or WebP file.') from exc
    if pixels is None:
        raise ValueError('This image could not be opened.')
    return pixels


def csv_export(prediction):
    fields = prediction.fields()
    out = io.StringIO(newline='')
    writer = csv.writer(out)
    writer.writerow(['vehicle', 'plate_category', 'plate_number', 'device', 'latency_ms', 'review_required', 'release'])
    def safe(value):
        text = str(value or '')
        return "'" + text if text.startswith(('=', '+', '-', '@', '\t', '\r', '\n')) else text
    writer.writerow([safe(fields.get('VC')), safe(fields.get('PC')), safe(fields.get('PN')),
                     prediction.result.actual_device, round(prediction.result.stage_latency_ms['end_to_end'], 2),
                     True, 'cambodia_image_v1'])
    return '﻿' + out.getvalue()


presentation = load('image_ui_v3_presentation', HERE / 'presentation.py')
theme = presentation.theme

# Declare clipboard paste component at module level
import streamlit.components.v1 as components
import base64

_COMP_PATH = (HERE / "components" / "clipboard_paste").resolve()
clipboard_paste = components.declare_component("clipboard_paste", path=str(_COMP_PATH))


def clear_prediction(st):
    st.session_state.pop('prediction', None)
    st.session_state.pop('prediction_signature', None)


def main():
    import streamlit as st
    st.set_page_config(page_title='Cambodia ALPR | Image recognition', page_icon='🚘', layout='wide')
    with st.sidebar:
        st.markdown('### Cambodia ALPR')
        st.caption('Vehicle & plate recognition')
        appearance = st.radio('Appearance', ['Dark', 'Light'], horizontal=True, key='appearance')
        st.divider()
        st.markdown('**Cambodian plates**')
        st.caption('Upload a Cambodian vehicle image to read its plate and vehicle category.')
        device = st.selectbox('Processing device', ['auto', 'cuda:0', 'cpu'],
                              format_func={'auto': 'Automatic · GPU preferred',
                                           'cuda:0': 'GPU', 'cpu': 'CPU'}.get,
                              help='Automatic uses CPU if the GPU availability check fails. You can also choose CPU explicitly.')
        st.caption('Images stay in memory during your session. Results are saved only when you download them.')
        st.divider()
        st.caption('JPG, PNG or WebP · Up to 20 MiB\n\nOne selected vehicle and plate per image.')
    theme(st, appearance)
    st.markdown('<div class="brand">CAMBODIA · VEHICLE & PLATE RECOGNITION</div>', unsafe_allow_html=True)
    st.title('A clearer view of every plate.')
    st.markdown('<p class="intro">Choose an image, recognize its plate, and review the result in one place.</p>', unsafe_allow_html=True)

    @st.cache_resource(show_spinner='Loading the selected models...')
    def engine(selected_device: str = 'auto'):
        from cambodia_alpr.engine import create_engine
        return create_engine(selected_device)

    left, right = st.columns([1, 1.6], gap='large')
    with left:
        st.subheader('1. Choose an image')
        uploaded = st.file_uploader('Upload a vehicle image', type=['jpg', 'jpeg', 'png', 'webp'],
                                    key='image_upload_' + str(st.session_state.get('upload_epoch', 0)))

        # Render clipboard component for Paste button and Ctrl+V handling
        pasted_val = clipboard_paste(key='clip_paste_' + str(st.session_state.get('upload_epoch', 0)))

        b1, b2 = st.columns(2)
        sample = b1.button('Try example', use_container_width=True)
        reset = b2.button('Clear', use_container_width=True)

        if reset:
            for key in ('image_payload', 'image_label', 'input_is_example', 'last_upload_digest'):
                st.session_state.pop(key, None)
            st.session_state['upload_epoch'] = st.session_state.get('upload_epoch', 0) + 1
            clear_prediction(st)
            st.rerun()

        if sample:
            try:
                record = read(BASE / 'example.json')
                payload = (ROOT / record['relative_path']).read_bytes()
                digest = hashlib.sha256(payload).hexdigest()
                if digest != record['image_sha256']:
                    raise ValueError('The example image no longer matches its recorded hash.')
                st.session_state.update(image_payload=payload, image_label='Example image', input_is_example=True)
                st.session_state['last_upload_digest'] = digest
                clear_prediction(st)
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))

        # Process clipboard paste data if received
        if pasted_val and isinstance(pasted_val, dict) and 'data' in pasted_val:
            data_str = pasted_val['data']
            if ',' in data_str:
                data_str = data_str.split(',', 1)[1]
            try:
                pasted_bytes = base64.b64decode(data_str)
                digest = hashlib.sha256(pasted_bytes).hexdigest()
                if digest != st.session_state.get('last_upload_digest'):
                    try:
                        # Validate size and format using existing decode function
                        _ = decode(pasted_bytes)
                        st.session_state.update(image_payload=pasted_bytes, image_label='Pasted image', input_is_example=False)
                        st.session_state['last_upload_digest'] = digest
                        clear_prediction(st)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
            except Exception as exc:
                st.error('Could not process pasted image: ' + str(exc))

        if uploaded is not None and not sample and not reset:
            payload = uploaded.getvalue()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != st.session_state.get('last_upload_digest'):
                st.session_state.update(image_payload=payload, image_label=uploaded.name, input_is_example=False)
                clear_prediction(st)
            st.session_state['last_upload_digest'] = digest
        elif uploaded is None and not pasted_val and not sample:
            pass

        payload = st.session_state.get('image_payload')
        image = None
        signature = (hashlib.sha256(payload).hexdigest(), device) if payload else None

        if st.session_state.get('prediction_signature') != signature:
            clear_prediction(st)
        if payload:
            try:
                image = decode(payload)
                st.image(image, channels='BGR', width='stretch', caption=st.session_state.get('image_label', 'Input image'))
                st.caption(f'{image.shape[1]:,} × {image.shape[0]:,} pixels')
            except ValueError as exc:
                clear_prediction(st)
                st.error(str(exc))
        recognize = st.button('Recognize plate', type='primary', disabled=image is None, use_container_width=True)
        if recognize:
            clear_prediction(st)
            try:
                with st.spinner('Reading vehicle and plate…'):
                    prediction = engine(device).infer(image, frame_id=signature[0], previews=True,
                                                    diagnostic=st.session_state.get('input_is_example', False))
                st.session_state['prediction'] = prediction
                st.session_state['prediction_signature'] = signature
            except (ValueError, RuntimeError, OSError, ImportError) as exc:
                st.error('Recognition could not finish. ' + str(exc))
                if device != 'cpu': st.caption('Choose CPU in the sidebar and try again.')
    with right:
        st.subheader('2. Review the result')
        prediction = st.session_state.get('prediction')
        if prediction is None:
            st.markdown('<div class="empty"><h3>Your result will appear here</h3><p>Upload a clear vehicle photo, or try the example.<br>Then select <strong>Recognize plate</strong>.</p></div>', unsafe_allow_html=True)
            return
        fields = prediction.fields()
        missing = [key for key in ('VC', 'PC', 'PN') if not fields.get(key)]
        ambiguous = prediction.association_details.get('ambiguity_review_required', False) if hasattr(prediction, 'association_details') else False
        if missing:
            st.warning('Partial result · Some fields could not be read. Available fields are shown below.')
        elif ambiguous:
            st.warning('Review needed · Several plate candidates are plausible.')
        else:
            st.info('Recognition complete · Please verify the text and plate ownership.')
        columns = st.columns(3)
        for col, key, label in zip(columns, ('VC', 'PC', 'PN'), ('Vehicle', 'Plate category', 'Plate number')):
            value = fields.get(key) or 'Unavailable'
            if key == 'PC': value = value.removeprefix('PC_') if value else 'Unavailable'
            col.metric(label, value)
        st.image(presentation.labeled_image(prediction), channels='BGR', width='stretch',
                 caption='Selected vehicle and plate')
        if 'plate' in prediction.previews:
            st.image(prediction.previews['plate'], channels='BGR', width=400,
                     caption='Rectified plate · Check the recognized text against this image')
        result = prediction.result
        st.caption(f"{result.actual_device.upper()} · {result.stage_latency_ms['end_to_end']:.0f} ms recognition · Model loading excluded")
        if result.device_fallback_reason: st.info('Using CPU. ' + result.device_fallback_reason)
        exported = prediction.export()
        exported['application_version'] = 'cambodia_image_v1'
        exported['source_image_sha256'] = signature[0] if signature else ''
        a, b = st.columns(2)
        a.download_button('Download JSON', json.dumps(exported, ensure_ascii=False, indent=2, allow_nan=False),
                          'cambodia_alpr_result.json', 'application/json', use_container_width=True)
        b.download_button('Download CSV', csv_export(prediction), 'cambodia_alpr_result.csv', 'text/csv', use_container_width=True)
        with st.expander('Details and processing status'):
            if st.session_state.get('input_is_example'): st.caption('This example is previously used development data.')
            st.caption('Model scores are uncalibrated. OCR sequence confidence and record correctness probability are unavailable.')
            stage_data = []
            for name, component in result.global_components.items():
                stage_data.append({
                    'Stage': name.replace('_', ' ').title(),
                    'Status': component.status.value if hasattr(component, 'status') else 'unknown',
                    'Time (ms)': component.latency_ms if hasattr(component, 'latency_ms') else 0,
                    'Details': ' '.join(issue.message for issue in component.issues if hasattr(issue, 'message') and issue.code != 'selection_policy') if hasattr(component, 'issues') else ''
                })
            st.dataframe(stage_data, hide_index=True)
            st.json(exported)
        st.caption('Cambodian plates only. Blurred, small or obscured plates may produce incorrect or partial text.')


if __name__ == '__main__':
    main()
