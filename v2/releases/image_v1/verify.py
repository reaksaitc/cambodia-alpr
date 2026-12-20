"""Reproduce the selected arm, repeat timings, CPU fallback and app contracts."""
import argparse
import json
import time
from support import *


def fingerprint(model):
    h = hashlib.sha256()
    for name,value in model.state_dict().items():
        a = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.numpy().tobytes())
    return h.hexdigest()


def preservation():
    manifest = read(HERE/'preservation_manifest.json')
    for row in manifest['files']:
        path = ROOT/row['path']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Protected file changed: '+row['path'])
    initial = read(V2/'metadata/protection_initial.json')['research_baseline_files']
    if {p.relative_to(ROOT).as_posix() for p in (ROOT/'research_baseline').rglob('*') if p.is_file()}!={r['path'] for r in initial}:
        raise ValueError('Baseline inventory changed')
    images = read(V2/'data/derived/phase4b_20261110T144956Z_4c475540/dataset_manifest.json')['records']
    if {p.resolve() for p in (ROOT/'Master_Dataset/images').rglob('*') if p.is_file()}!={(ROOT/r['relative_path']).resolve() for r in images}:
        raise ValueError('Master image inventory changed')
    return {'passed_for_checked_scope':True,'files_verified':len(manifest['files']),
        'master_images':1525,'baseline_files':len(initial),'original_annotations_verified':True,
        'environment_writes_permitted':False,'whole_environment_directory_hash':False,
        'git_directory_byte_equality_certified':False,'C_access_required':False}


def main(ui=False, fixtures_only=False):
    out = runtime('verification',network=ui)
    manifest = verify_assets()
    import cv2
    import numpy as np
    import psutil
    import torch
    from engine import ReleaseEngine
    if not torch.cuda.is_available(): raise RuntimeError('GPU release verification requires available CUDA')
    rows = read(REFERENCE/'inputs.json')['records']
    archive = {}
    with (REFERENCE/'evaluation/observations.jsonl').open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            if row['repeat']==0 and row['arm']=='retained__raw': archive[row['image_id']]=row
    fixture_ids = [2,158,205,474,839,1195,1377,1455]
    if fixtures_only: rows=[r for r in rows if r['image_id'] in fixture_ids]
    e = ReleaseEngine('cuda:0')
    models = {'vehicle':e.models.vc_model.model,'plate':e.models.plate_model.model,
        'PN_region':e.models.pn_locator_model.model,'PC':e.models.pc_model,'OCR':e.svtr,
        'corners':e.corner_models['spatial_g3'][0]}
    before = {k:fingerprint(m) for k,m in models.items()}
    for m in models.values(): m.requires_grad_(False)
    def pixels(row):
        payload = (ROOT/row['relative_path']).read_bytes()
        assert hashlib.sha256(payload).hexdigest()==row['image_sha256']
        return cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
    for row in rows[:2]: e.infer(pixels(row),previews=True,diagnostic=True)
    torch.cuda.reset_peak_memory_stats()
    latency,observations,repeat_fields = [],[],{}
    rss = 0
    for repeat in range(2):
        for index,row in enumerate(rows):
            image = pixels(row)
            torch.cuda.synchronize();started = time.perf_counter()
            pred = e.infer(image,str(row['image_id']),previews=True,diagnostic=True)
            torch.cuda.synchronize();wall = (time.perf_counter()-started)*1000
            expected = archive[row['image_id']]
            status = {k:v.status.value for k,v in pred.result.global_components.items()}
            actual = pred.fields()
            if actual!=expected['fields'] or status!=expected['stage_status']:
                raise AssertionError('Release recognition differs from frozen selected arm: '+str(row['image_id'])+' '+str(actual))
            record = pred.result.records[0] if pred.result.records else None
            box = [getattr(record.vehicle_geometry.value,k) for k in ('x1','y1','x2','y2')] if record else None
            if box!=expected['vehicle_box']: raise AssertionError('Selected vehicle changed')
            if e.models.vc_model.last_boxes!=expected['raw_vehicle_proposals']: raise AssertionError('Raw vehicle outputs changed')
            if pred.association_details['candidates']!=expected['association_details']['candidates']:
                raise AssertionError('Raw plate proposals changed')
            if pred.association_details['selected_index']!=expected['association_details']['selected_index']:
                raise AssertionError('Selected plate changed')
            if repeat and actual!=repeat_fields[row['image_id']]: raise AssertionError('Nondeterministic recognition')
            repeat_fields[row['image_id']]=actual
            latency.append(wall)
            rss = max(rss,psutil.Process().memory_info().rss)
            observations.append({'image_id':row['image_id'],'image_sha256':row['image_sha256'],'repeat':repeat,
                'fields':actual,'wall_ms':wall,'stage_ms':dict(pred.result.stage_latency_ms),'matches_archive':True,
                'full_record_correct':expected['full_record_correct'],'policy_full_record_correct':expected['policy_full_record_correct'],
                'structured_result':pred.export()})
            if (index+1)%40==0: print('RELEASE_REPLAY',repeat+1,index+1,'/',len(rows),flush=True)
    after = {k:fingerprint(m) for k,m in models.items()}
    if before!=after: raise AssertionError('Inference changed model tensors')
    cpu = ReleaseEngine('cpu')
    cpu_results=[]
    lookup={r['image_id']:r for r in rows}
    for i in fixture_ids:
        if i not in lookup: continue
        pred = cpu.infer(pixels(lookup[i]),str(i),previews=True,diagnostic=True)
        cpu_results.append({'image_id':i,'fields':pred.fields(),'matches_GPU_fields':pred.fields()==archive[i]['fields'],
            'latency_ms':pred.result.stage_latency_ms['end_to_end'],'device':pred.result.actual_device})
    if not all(r['matches_GPU_fields'] for r in cpu_results): raise AssertionError('CPU fixture fields differ; review before release')
    # Probe fallback explicitly; no hardware/environment modification.
    from unittest.mock import patch
    with patch.object(torch.cuda,'is_available',return_value=False):
        fallback = ReleaseEngine('auto')
    fp = fallback.infer(pixels(rows[0]),previews=False,diagnostic=True)
    fallback_ok = fp.result.actual_device=='cpu' and bool(fp.result.device_fallback_reason) and fp.fields()==archive[rows[0]['image_id']]['fields']
    if not fallback_ok: raise AssertionError('Automatic CPU fallback contract failed')
    del fallback,fp,cpu
    ui_report = None
    if ui:
        from tests_ui import run_ui
        ui_report = run_ui()
        save(out/'ui_checks.json',ui_report)
    report = {'passed':True,'role':'development_diagnostic','images':len(rows),'repeats':2,'observations':len(observations),
        'reference_arm':'retained__raw','fields_status_vehicle_and_plate_proposals_match_archive':True,
        'repeated_fields_identical':True,'weights_before_after':before,'weights_unchanged':before==after,
        'CPU_fixtures':cpu_results,'automatic_CPU_fallback_injected_probe_passed':fallback_ok,
        'warm_wall_p50_ms':float(np.median(latency)),'warm_wall_p95_ms':float(np.percentile(latency,95)),
        'loading_ms':e.release_loading_ms,'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'sampled_RSS_peak_bytes_during_replay':rss,
        'timing_scope':'Synchronized inference with UI previews; excludes image read/decode/model loading/render. Memory is a shared-process peak, not per-model cost.',
        'reference_metrics_replayed':manifest['reference_metrics'] if len(rows)==177 else None,
        'UI_checks_passed':ui_report['passed'] if ui_report else None,'fresh_holdout_scored':False,'training_updates':0}
    save(out/'predictions.json',{'records':observations})
    save(out/'verification.json',report)
    save(out/'preservation.json',preservation())
    verify_assets()
    print('IMAGE_RELEASE_VERIFIED',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ui',action='store_true')
    parser.add_argument('--fixtures-only',action='store_true')
    args=parser.parse_args()
    main(args.ui,args.fixtures_only)
