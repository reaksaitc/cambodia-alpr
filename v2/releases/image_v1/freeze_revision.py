"""Record the Windows localhost test fix without overwriting the initial freeze."""
from support import *


def main():
    old = read(HERE/'release_manifest.json')
    allowed = {'support.py','engine.py','verify.py','tests_ui.py'}
    changed=[]
    for item in old['assets']:
        path = ROOT/item['path']
        if sha(path)!=item['sha256']:
            if path.parent!=HERE or path.name not in allowed:
                raise ValueError('Unexpected revision asset: '+item['path'])
            changed.append({'path':item['path'],'previous_sha256':item['sha256'],'sha256':sha(path)})
            item.update(sha256=sha(path),bytes=path.stat().st_size)
    old['revision'] = {'number':2,'initial_manifest_sha256':sha(HERE/'release_manifest.json'),
        'reason':'Allow local-only Windows asyncio socketpair in UI verification; correct AppTest state setter; bind exports to revised manifest. No neural/prediction rule change.',
        'changed_assets':changed,'previous_attempt':'runs/verification_20261212T144504Z_27dccbc3',
        'previous_attempt_outcome':'354/354 CUDA archive replays, CPU fixtures and fallback reached completion; UI setup blocked by local socket guard before final reports were saved. Not a completed verification receipt.'}
    p=HERE/'freeze_revision.py'
    old['assets'].append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    save(MANIFEST,old)
    verify_assets()
    print('RELEASE_REVISION_FROZEN',len(changed),flush=True)


if __name__=='__main__': main()
