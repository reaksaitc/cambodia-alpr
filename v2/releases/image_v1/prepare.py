"""Freeze this additive release and verify existing protected content first."""
from pathlib import Path
import ast
import importlib.metadata
from support import *


def entry(path):
    return {'path':path.relative_to(ROOT).as_posix(),'bytes':path.stat().st_size,'sha256':sha(path)}


def main():
    if (HERE/'release_manifest.json').exists():
        raise FileExistsError('Release is already frozen. Use a new version for changes.')
    protected = {r['path']:r for r in read(REFERENCE/'freeze.json')['files']}
    protected.update({r['path']:r for r in read(REFERENCE.parents[1]/'completion_inventory.json')['files']})
    master = V2/'data/derived/phase4b_20261110T144956Z_4c475540/dataset_manifest.json'
    for row in read(master)['records']:
        path = ROOT/row['relative_path']
        protected[row['relative_path']] = {'path':row['relative_path'],'bytes':path.stat().st_size,'sha256':row['image_sha256']}
    initial = read(V2/'metadata/protection_initial.json')
    for row in initial['research_baseline_files']:
        protected[row['path']] = row
    baseline = read(ROOT/'research_baseline/baseline_config.json')
    for row in baseline['protected_root_files']+baseline['active_checkpoints']:
        old = protected.get(row['path'])
        if old and old['sha256']!=row['sha256']: raise ValueError('Conflicting preservation reference')
        path = ROOT/row['path']
        protected[row['path']] = {'path':row['path'],'bytes':path.stat().st_size,'sha256':row['sha256']}
    if sha(ROOT/'Master_Dataset/annotations_master.json')!=baseline['annotation_sha256']:
        raise ValueError('Original master annotations changed')
    for row in protected.values():
        path = ROOT/row['path']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Existing protected input changed: '+row['path'])
    # Additive release; prior apps, configuration and engine source also stay fixed.
    for folder in ('src','apps','configs','scripts'):
        for path in (V2/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                protected[path.relative_to(ROOT).as_posix()] = entry(path)
    protection = {'files':sorted(protected.values(),key=lambda r:r['path']),
        'master_images':1525,'baseline_files':len(initial['research_baseline_files']),
        'annotation_sha256':baseline['annotation_sha256'], 'full_environment_hash':False,
        'git_directory_byte_equality_certified':False,'C_access_required':False}
    if (HERE/'preservation_manifest.json').exists():
        if read(HERE/'preservation_manifest.json')!=protection: raise ValueError('Preparation inputs changed')
    else: save(HERE/'preservation_manifest.json',protection)
    source = V2/'experiments/vehicle_selection_recovery_v1/policy.py'
    text = source.read_text(encoding='utf-8')
    old = 'from common import load,OLD_RULE,STRICT'
    if text.count(old)!=1: raise ValueError('Unexpected selected-policy imports')
    derived = text.replace(old,'from support import load,OLD_RULE,STRICT')
    if (HERE/'selected_policy.py').exists():
        if (HERE/'selected_policy.py').read_text(encoding='utf-8')!=derived: raise ValueError('Derived policy changed')
    else:
        with (HERE/'selected_policy.py').open('x',encoding='utf-8') as f: f.write(derived)
    protocol = read(REFERENCE/'protocol.json')
    selected = {'vehicle':{'path':protocol['vehicle']['checkpoint'],'sha256':protocol['vehicle']['sha256']}}
    for name,path in [('plate','plate.pt'),('number_region','pn_bbx.pt'),('plate_category','pc_resnet18_v21_best.pt')]:
        selected[name] = {'path':path,'sha256':sha(ROOT/path),'origin':'retained V1 checkpoint; historical training recipe incomplete'}
    ocr = read(V2/'configs/image_application_v3.json')
    selected['ocr'] = {'path':'v2/'+ocr['T1_checkpoint'],'sha256':ocr['T1_sha256'],'origin':'V2 SVTRv2-T T1 adaptation, epoch12'}
    registry = read(V2/'models/corner_spatial_head_v1_20261116T144223Z_b8245a6f.json')
    selected['corners'] = {'path':'v2/'+registry['checkpoint'],'sha256':registry['sha256'],'origin':'V2 spatial G3, best validation epoch46'}
    paths = {ROOT/r['path'] for r in selected.values()}
    paths.update([OLD_RULE,STRICT,source,V2/'experiments/vehicle_reader_preflight_v1/reader.py'])
    for folder in ('src/alpr','configs'):
        paths.update(p for p in (V2/folder).glob('*') if p.is_file())
    source_root = V2/ocr['svtr_source']
    paths.update(p for p in source_root.rglob('*') if p.is_file() and p.suffix in ('.py','.yml','.yaml','.txt') and '__pycache__' not in p.parts)
    paths.add(V2/ocr['svtr_architecture'])
    package = V2/'.venv-gpu/Lib/site-packages/ultralytics'
    # The constructor resolves the n-scale alias against the actual yolo26.yaml.
    paths.update(package/p for p in ('nn/tasks.py','nn/modules/head.py','nn/modules/block.py','nn/modules/conv.py','utils/nms.py','utils/ops.py','cfg/models/26/yolo26.yaml'))
    paths.update(p for p in HERE.glob('*.py'))
    for path in paths:
        if not path.is_file(): raise ValueError('Missing release asset: '+str(path))
        if path.suffix=='.py': ast.parse(path.read_text(encoding='utf-8-sig'))
    packages = {d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[str(V2/'.venv-gpu/Lib/site-packages')])}
    save(HERE/'environment_versions.json',{'python_expected':'3.12.9','packages':dict(sorted(packages.items())),
        'environment':'v2/.venv-gpu','installation_performed':False})
    rows = read(REFERENCE/'inputs.json')['records']
    example = next(r for r in rows if r['image_id']==2)
    save(HERE/'example.json',{k:example[k] for k in ('image_id','relative_path','image_sha256')})
    paths.update([HERE/'example.json',HERE/'environment_versions.json'])
    metrics = read(REFERENCE/'evaluation/analysis.json')['metrics']['retained__raw']
    save(HERE/'release_manifest.json',{'release_id':'cambodia_image_v1','scope':'image_only_single_selected_vehicle',
        'selected':selected,'association':'Frozen soft full-quad preference with usable-center fallback; at most3 vehicles',
        'rectifier':'spatial_g3','ocr':'T1','reference_arm':'retained__raw','reference_run':REFERENCE.relative_to(ROOT).as_posix(),
        'reference_metrics':metrics,'metrics_role':'development_diagnostic','independent_test_performance_available':False,
        'assets':[entry(p) for p in sorted(paths)],'policy_derivation':{'source':entry(source),
        'change':'Only replace the common import with release support; all selection logic is unchanged.'},
        'CPU_note':'Same model/settings on CPU; compare numerically and semantically on regression fixtures, no bitwise CUDA claim.'})
    print('RELEASE_FROZEN',len(paths),'assets;',len(protected),'protected files',flush=True)


if __name__=='__main__': main()
