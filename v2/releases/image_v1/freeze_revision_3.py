"""Freeze graceful handling of Ultralytics' optional Pillow decoder fallback."""
from support import *


def main():
    previous = HERE/'release_manifest_v2.json'
    manifest = read(previous)
    allowed = {'support.py','app.py'}
    changes = []
    for item in manifest['assets']:
        path = ROOT/item['path']
        if sha(path)!=item['sha256']:
            if path.parent!=HERE or path.name not in allowed: raise ValueError('Unexpected release change')
            changes.append({'path':item['path'],'previous_sha256':item['sha256'],'sha256':sha(path)})
            item.update(sha256=sha(path),bytes=path.stat().st_size)
    manifest['revision_history'] = [manifest.pop('revision')]
    manifest['revision'] = {'number':3,'previous_manifest_sha256':sha(previous),'changed_assets':changes,
        'reason':'Catch optional decoder ImportError for corrupt uploads after Ultralytics patches PIL.Image.open. Supported image preprocessing and all model predictions are unchanged; no package installation.',
        'previous_attempt':'runs/verification_20261212T144745Z_bf2b40c0',
        'previous_attempt_outcome':'354 CUDA replays, CPU fixtures, automatic fallback and UI through CPU/failure recovery passed. Invalid-upload UI test exposed missing optional pi_heif fallback; attempt stopped before final reports. Retained without overwrite.'}
    p=HERE/'freeze_revision_3.py'
    manifest['assets'].append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    save(MANIFEST,manifest)
    verify_assets()
    print('RELEASE_REVISION_3_FROZEN',len(changes),flush=True)


if __name__=='__main__': main()
