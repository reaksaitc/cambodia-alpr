"""Release paths, exclusive artifacts, and offline runtime confinement."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
import uuid

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ALPR_ASSET_ROOT"]).resolve()
V2 = ROOT / "v2"
PRIVATE_RELEASE = V2 / "releases/image_v1"
OLD_RULE = V2 / 'experiments/association_v1/policy.py'
STRICT = V2 / 'experiments/vehicle_association_square_v1/policy.py'
REFERENCE = V2 / 'experiments/plate_visible_association_v1/runs/comparison_20261212T133051Z_63eafd15'
MANIFEST_RUNTIME = PRIVATE_RELEASE / 'release_manifest_runtime.json'
MANIFEST_V4 = PRIVATE_RELEASE / 'release_manifest_v4.json'
MANIFEST = MANIFEST_RUNTIME if MANIFEST_RUNTIME.exists() else MANIFEST_V4


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError('Output outside release')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_assets(manifest_file=None):
    manifest_path = Path(manifest_file) if manifest_file else PRIVATE_RELEASE / "release_manifest_runtime.json"
    manifest = read(manifest_path)

    import ultralytics
    package = Path(ultralytics.__file__).resolve().parent
    prefix = "v2/.venv-gpu/Lib/site-packages/ultralytics/"
    is_runtime = manifest_path.resolve() == (PRIVATE_RELEASE / "release_manifest_runtime.json").resolve()

    for item in manifest["assets"]:
        rel = item["path"]
        path = package / rel[len(prefix):] if rel.startswith(prefix) else ROOT / rel

        if not path.is_file():
            raise FileNotFoundError(str(path))

        if path.stat().st_size == item["bytes"] and sha(path) == item["sha256"]:
            continue

        if is_runtime and item.get("text_eol"):
            lf = path.read_bytes().replace(b"\r\n", b"\n")
            crlf = lf.replace(b"\n", b"\r\n")
            if any(len(b) == item["bytes"] and hashlib.sha256(b).hexdigest() == item["sha256"] for b in (lf, crlf)):
                continue

        raise ValueError("Release dependency changed: " + rel)

    return manifest


def runtime(label, network=False):
    sys.dont_write_bytecode = True
    out = HERE / 'runs' / (label + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    cache = out / 'runtime'
    for name in ('temp', 'torch', 'yolo', 'matplotlib', 'cuda', 'xdg', 'config'):
        (cache / name).mkdir(parents=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', TEMP=str(cache/'temp'), TMP=str(cache/'temp'),
        TORCH_HOME=str(cache/'torch'), YOLO_CONFIG_DIR=str(cache/'yolo'), MPLCONFIGDIR=str(cache/'matplotlib'),
        CUDA_CACHE_PATH=str(cache/'cuda'), XDG_CACHE_HOME=str(cache/'xdg'), XDG_CONFIG_HOME=str(cache/'config'),
        CUBLAS_WORKSPACE_CONFIG=':4096:8', YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', HF_HUB_OFFLINE='1',
        STREAMLIT_BROWSER_GATHER_USAGE_STATS='false')
    def guard(path):
        if isinstance(path, (str, bytes, os.PathLike)) and not Path(os.fsdecode(path)).resolve().is_relative_to(out):
            raise PermissionError('Write outside release runtime: ' + str(path))
    def audit(event, args):
        if event == 'open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
            guard(args[0])
        elif event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.utime', 'os.truncate'}:
            guard(args[0])
        elif event in {'os.rename', 'os.link', 'os.symlink'}:
            for path in args[:2]: guard(path)
        elif event == 'socket.connect':
            address = args[1]
            if not network or not isinstance(address, tuple) or address[0] not in ('127.0.0.1', '::1', 'localhost'):
                raise PermissionError('Only local application connections are allowed')
    sys.addaudithook(audit)
    # Public package is configured by the launcher.
    print('RELEASE_RUN', out, flush=True)
    return out
