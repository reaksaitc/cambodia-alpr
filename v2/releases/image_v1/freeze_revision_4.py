"""Freeze a file-picker reset UX fix after the previous full checks passed."""
from support import *


def main():
    previous = HERE/'release_manifest_v3.json'
    manifest = read(previous)
    allowed = {'support.py','app.py','tests_ui.py'}
    changes=[]
    for item in manifest['assets']:
        path = ROOT/item['path']
        if sha(path)!=item['sha256']:
            if path.parent!=HERE or path.name not in allowed: raise ValueError('Unexpected release change')
            changes.append({'path':item['path'],'previous_sha256':item['sha256'],'sha256':sha(path)})
            item.update(sha256=sha(path),bytes=path.stat().st_size)
    manifest['revision_history'].append(manifest.pop('revision'))
    manifest['revision'] = {'number':4,'previous_manifest_sha256':sha(previous),'changed_assets':changes,
        'reason':'Reset the uploader widget as well as image/result session state on Clear, allowing the same file to be selected again. Add integration checks for clear/reuse. No recognition changes.',
        'previous_passed_verification':'runs/verification_20261212T145109Z_384de87c'}
    p=HERE/'freeze_revision_4.py'
    manifest['assets'].append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    save(MANIFEST,manifest)
    verify_assets()
    print('RELEASE_REVISION_4_FROZEN',len(changes),flush=True)


if __name__=='__main__': main()
