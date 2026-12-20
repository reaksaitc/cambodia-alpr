"""Real Streamlit integration tests with selected models and injected failures."""
import hashlib
import json
from unittest.mock import patch
from support import HERE, ROOT, V2, REFERENCE, read, sha


def run_ui():
    from streamlit.testing.v1 import AppTest
    from engine import ReleaseEngine
    from app import decode, csv_export
    rows = {r['image_id']:r for r in read(REFERENCE/'inputs.json')['records']}
    archive = {}
    with (REFERENCE/'evaluation/observations.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['repeat']==0 and r['arm']=='retained__raw': archive[r['image_id']]=r
    checks = {}
    at = AppTest.from_file(str(HERE/'app.py'),default_timeout=180).run()
    def healthy():
        if at.exception: raise AssertionError(str(at.exception))
    def click(label):
        next(b for b in at.button if b.label==label).click().run()
        healthy()
    def inject(i):
        row = rows[i]
        payload = (ROOT/row['relative_path']).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==row['image_sha256']
        for key,value in {'image_payload':payload,'image_label':f'Regression {i}','input_is_example':True}.items():
            at.session_state[key]=value
        at.run();healthy()
    healthy()
    checks['single_fixed_pipeline_no_model_selector'] = len(at.selectbox)==1
    checks['initial_dark_mode_and_disabled_recognition'] = at.radio[0].value=='Dark' and next(b for b in at.button if b.label=='Recognize plate').disabled
    click('Try example');click('Recognize plate')
    prediction = at.session_state['prediction']
    checks['example_matches_frozen_selected_pipeline'] = prediction.fields()==archive[2]['fields']
    checks['three_fields_and_two_exports'] = len(at.metric)==3 and len(at.get('download_button'))==2
    checks['actual_selected_reader_exported'] = prediction.ocr_details['selected']=='T1'
    checks['JSON_is_serializable'] = bool(json.dumps(prediction.export(),allow_nan=False))
    checks['CSV_contains_text_and_header'] = prediction.fields()['PN'] in csv_export(prediction) and 'plate_number' in csv_export(prediction)
    checks['plate_and_annotated_previews'] = all(k in prediction.previews for k in ('annotated','plate'))
    at.radio[0].set_value('Light').run();healthy()
    checks['theme_switch_keeps_result'] = at.radio[0].value=='Light' and len(at.metric)==3
    at.radio[0].set_value('Dark').run();healthy()
    checks['dark_switch_keeps_result'] = at.radio[0].value=='Dark' and len(at.metric)==3
    with patch.object(ReleaseEngine,'_read_number',side_effect=RuntimeError('Injected OCR failure')):
        click('Recognize plate')
    prediction = at.session_state['prediction']
    checks['OCR_failure_keeps_PC_partial'] = 'PC' in prediction.fields() and 'PN' not in prediction.fields() and bool(at.warning)
    with patch.object(ReleaseEngine,'_classify',side_effect=RuntimeError('Injected PC failure')):
        click('Recognize plate')
    prediction = at.session_state['prediction']
    checks['PC_failure_keeps_PN_partial'] = prediction.fields().get('PN')==archive[2]['fields']['PN'] and 'PC' not in prediction.fields()
    click('Recognize plate')
    checks['recovers_after_component_errors'] = at.session_state['prediction'].fields()==archive[2]['fields']
    inject(1455)
    checks['image_change_clears_old_result'] = len(at.metric)==0
    click('Recognize plate')
    checks['known_error_not_rewritten'] = at.session_state['prediction'].fields()==archive[1455]['fields']
    at.selectbox[0].select('cpu').run();healthy()
    checks['device_change_clears_old_result'] = len(at.metric)==0
    click('Try example');click('Recognize plate')
    checks['CPU_inference_works'] = at.session_state['prediction'].result.actual_device=='cpu' and at.session_state['prediction'].fields()==archive[2]['fields']
    with patch.object(ReleaseEngine,'infer',side_effect=RuntimeError('Injected request failure')):
        click('Recognize plate')
    checks['request_failure_clears_old_result'] = bool(at.error) and len(at.metric)==0
    at.session_state['image_payload']=b'invalid image'
    at.run();healthy()
    checks['bad_image_has_no_old_result'] = bool(at.error) and len(at.metric)==0
    for payload,key in [(b'broken','decoder_rejects_bad_image'),(b'x'*(20*1024**2+1),'decoder_rejects_oversize')]:
        try:
            decode(payload);checks[key]=False
        except ValueError: checks[key]=True
    click('Clear')
    checks['clear_removes_payload_and_result'] = 'image_payload' not in at.session_state and len(at.metric)==0
    checks['clear_resets_file_picker'] = at.get('file_uploader')[0].key=='image_upload_1'
    click('Try example');click('Recognize plate')
    checks['new_input_after_clear_is_usable'] = at.session_state['prediction'].fields()==archive[2]['fields']
    if not all(checks.values()): raise AssertionError({k:v for k,v in checks.items() if not v})
    return {'passed':True,'checks':checks,'method':'Real Streamlit AppTest with GPU/CPU inference; injected failures are tests, not measured model failures.'}
