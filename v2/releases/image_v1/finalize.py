"""Produce the release receipt only after inference/UI/preservation checks pass."""
import argparse
import sys
import urllib.request
from support import *


def main(run, port):
    run = Path(run).resolve(strict=True)
    if run.parent!=HERE/'runs': raise ValueError('Wrong verification directory')
    report = read(run/'verification.json')
    ui = read(run/'ui_checks.json')
    integrity = read(run/'preservation.json')
    if not (report['passed'] and report['images']==177 and report['observations']==354
        and ui['passed'] and integrity['passed_for_checked_scope']):
        raise ValueError('Full release checks have not passed')
    manifest = verify_assets()
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health',timeout=10) as response:
        health = {'status':response.status,'body':response.read().decode('utf-8')}
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/',timeout=10) as response:
        page = {'status':response.status,'bytes':len(response.read())}
    if health!={'status':200,'body':'ok'} or page['status']!=200:
        raise ValueError('Local server failed its smoke check')
    receipt = {'release_id':manifest['release_id'],'release_manifest_sha256':sha(MANIFEST),
        'verification_directory':run.relative_to(ROOT).as_posix(),'verification_sha256':sha(run/'verification.json'),
        'inference_passed':True,'UI_checks_passed':len(ui['checks']),'preservation_passed_for_checked_scope':True,
        'server':{'health':health,'page':page,'port':port,'binding':'127.0.0.1'},
        'visual_browser_review_completed':False,'visual_review_limitation':'Computer-use browser host unavailable; real Streamlit AppTest completed, screen layout remains for user preview.',
        'python':sys.version,'installation_performed':False,'training_updates':0,'production_scope':'local single-user image application',
        'remaining':['User visual preview','Independent physical backup','Independent final research evaluation','Reproducible retraining of remaining retained V1 components if required by paper','Video/tracking/backend deferred'],
        'initial_failed_verification_attempts_preserved':True}
    save(HERE/'completion_receipt.json',receipt)
    m = report['reference_metrics_replayed']
    env = read(HERE/'environment_versions.json')['packages']
    content = f'''# Image-only V2 release completion — 12 December 2026

The reduced scope is complete for a local single-user image application. The new
release is additive under `v2/releases/image_v1/`. Original applications,
environments, annotations, checkpoints, dataset and prior results are retained.
No model was trained, no package installed, and no C: snapshot accessed.

## Launch

From `D:\\model` in Git Bash:

```bash
./v2/.venv-gpu/Scripts/python.exe -B v2/releases/image_v1/launch.py
```

Open http://127.0.0.1:8505. Stop with Ctrl+C. The verification preview server
is temporary and will be stopped after this receipt is saved. The existing V1
environment need not be activated or modified.

## Delivered

- One fixed pipeline: retrained YOLO26n vehicle detector, retained plate detector,
  frozen full-quad preference/center fallback, spatial G3, retained PN-region/PC,
  and adapted SVTRv2-T T1 OCR. No experimental model menus.
- Image upload/example, dark/light appearance, selected-vehicle/plate preview,
  rectified plate, useful partial fields, measured device/latency, JSON and CSV.
- Offline models; per-device shared inference lock; local-only server; runtime
  writes/caches confined to new D: release runs. Uploads/predictions stay in
  session memory unless downloaded. CSV text is spreadsheet-formula escaped.
- Active `release_manifest_v4.json`, source/checkpoint hashes, package versions,
  exact provenance, README and methodology. All previous freeze versions remain.

## Verification

Run: `{run.relative_to(ROOT).as_posix()}`.

Both GPU passes exactly reproduced all177 archived predictions, raw vehicle
proposals, selected vehicle boxes, raw plate candidates, selected plate indices
and component statuses. There were354 live replay observations. Model-state
fingerprints were identical before/after; repeated predictions matched.
Eight CPU fixtures matched the archived rounded output fields. An injected
unavailable-CUDA probe executed automatic CPU fallback successfully.

| Frozen reference metric | Correct / denominator |
|---|---:|
| Vehicle class, legacy reference | {m['vc_correct']['correct']}/{m['vc_correct']['denominator']} |
| Plate category | {m['pc_correct']['correct']}/{m['pc_correct']['denominator']} |
| Plate-number exact | {m['pn_correct']['correct']}/{m['pn_correct']['denominator']} |
| Complete record, legacy reference | {m['full_record_correct']['correct']}/{m['full_record_correct']['denominator']} |
| Complete record, resolved body policy | {m['policy_full_record_correct']['correct']}/{m['policy_full_record_correct']['denominator']} |

These are replayed development diagnostics. All failures remain in applicable
denominators; the body policy excludes the same three unresolved vehicle labels.
They are not independent test results. Original V1's34/50 uses a different sample
set and cannot be used for a direct percentage improvement claim.

Warm wall median: **{report['warm_wall_p50_ms']:.1f} ms/image**.
Warm wall p95: **{report['warm_wall_p95_ms']:.1f} ms/image**.
Initial model loading: **{report['loading_ms']/1000:.1f} seconds**.
GPU peak allocated/reserved: **{report['GPU_peak_allocated_bytes']/1024**2:.1f} / {report['GPU_peak_reserved_bytes']/1024**2:.1f} MiB**.
Sampled replay-process RSS peak: **{report['sampled_RSS_peak_bytes_during_replay']/1024**2:.1f} MiB**.
Latency includes live inference/selection and previews; excludes reading,
decoding, initial loading and browser rendering. Resource peaks are shared-process
measurements. Two passes are not a multi-user production benchmark. The compatible
base loader also initializes some unused legacy models before replacement; that
startup overhead is preserved rather than changing evaluated recognition code.

All **{len(ui['checks'])} real Streamlit AppTest checks passed**, covering one pipeline,
dark/light state, three fields, previews, both exports, changed image/device,
CPU inference, component failures, request failure, invalid/oversize uploads and
clear/reset. The localhost health and HTML endpoints returned200. Browser host
access was unavailable, so screenshot/layout review is explicitly incomplete.
User visual preview is the next release acceptance check.

## Integrity and limitations

{integrity['files_verified']} protected files were checked against preserved hashes,
including1525 master images, original annotations and{integrity['baseline_files']}
baseline files. Master-image and baseline inventories also matched. Python writes
were confined to newly generated run directories. Whole environment-directory
hashes and whole `.git` byte equality are not certified; prior Git inventory
limitations are not repaired or hidden.

The two initial verification attempts are retained. One stopped at Windows
asyncio's loopback socket under the offline guard; the next revealed an optional
Ultralytics/Pillow decoder ImportError on corrupt input. The fixes permit only
local UI connections and display a normal upload error, without installing the
optional package. Revision4 also resets the file picker when Clear is selected.
No neural prediction settings changed; active revision4 was
fully verified afterward.

PyTorch: `{env.get('torch')}`; torchvision: `{env.get('torchvision')}`;
Ultralytics: `{env.get('ultralytics')}`; Streamlit: `{env.get('streamlit')}`.
Full installed distribution versions are captured separately. The application
reuses existing source/weights in the project; deleting prior experiment
directories or checkpoints can break it. Use the release dependency manifest
before any later archival. C: and D: remain on the same SSD, so the temporary
safety snapshot is not physical-disk-failure protection.

## Deferred scope

Video, tracking, backend services, more model exploration and retraining every
remaining V1 component are deferred. This delivers the agreed working-image
milestone, not a completed all-new-model scientific study. PC/OCR are independent
after a number region is available; that detector remains their shared dependency.
Uncalibrated scores are not correctness probabilities, and plate ownership is
never asserted as verified. Independent research evaluation and the paper's final
claims remain separate work. See methodology.md for exact training/reuse status.

## Next action

Launch the new release, try representative Cambodian photos, switch appearance,
and review the text against the plate crop. Record any image-specific failure
before deciding whether a narrowly scoped model change is justified. No additional
training or model replacement is scheduled by this release.
'''
    with (HERE/'completion_report.md').open('x',encoding='utf-8') as f: f.write(content)
    paths = sorted(p for p in HERE.rglob('*') if p.is_file() and 'runtime' not in p.relative_to(HERE).parts)
    inventory = [{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]
    save(HERE/'release_inventory.json',{'files':inventory,'runtime_caches_excluded':True,'new_files_only':True})
    for item in inventory:
        p = ROOT/item['path']
        assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    print('IMAGE_RELEASE_COMPLETED',len(inventory),'verified artifacts',HERE/'completion_report.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--port',type=int,default=8505)
    args=parser.parse_args()
    main(args.run,args.port)
