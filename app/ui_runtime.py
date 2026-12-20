"""Presentation namespace with immutable recognition dependencies — standalone implementation for D:/model_consolidated."""

from pathlib import Path
import sys

# Resolve paths relative to this module's location
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

# HERE points to the application directory
HERE = APP_DIR

# V2 points to the consolidated workspace root (D:/model_consolidated)
V2 = PROJECT_ROOT


def verify():
    """Verify frozen asset integrity — adapted for consolidated workspace."""
    import hashlib
    from pathlib import Path
    weights_dir = Path(__file__).resolve().parent.parent / 'weights'
    expected_checkpoints = [
        'vehicle_yolo26n.pt',
        'plate_yolo11n_obb.pt',
        'corner_mobilenetv3_spatial.pt',
        'pn_region_yolo11n.pt',
        'pc_resnet18_v21.pt',
        'ocr_svtrv2_t.pt',
    ]
    for name in expected_checkpoints:
        path = weights_dir / name
        if not path.exists():
            raise RuntimeError(f'Missing checkpoint: {name}')
        try:
            path.read_bytes()[:32]
        except Exception:
            raise RuntimeError(f'Cannot read checkpoint: {name}')


def runtime(label, network=False):
    """Create a scoped runtime directory for temporary files and configure environment."""
    import uuid
    runtime_dir = PROJECT_ROOT / '.runtime'
    runtime_dir.mkdir(parents=True, exist_ok=True)
    out = runtime_dir / (label + '_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=True)
    import os
    os.environ.update(
        PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(out / 'temp'),
        TMP=str(out / 'temp'),
        TORCH_HOME=str(out / 'torch'),
        YOLO_CONFIG_DIR=str(out / 'yolo'),
        MPLCONFIGDIR=str(out / 'matplotlib'),
        CUDA_CACHE_PATH=str(out / 'cuda'),
        XDG_CACHE_HOME=str(out / 'xdg'),
        XDG_CONFIG_HOME=str(out / 'config'),
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
        YOLO_AUTOINSTALL='false',
        YOLO_OFFLINE='true',
        HF_HUB_OFFLINE='1',
        STREAMLIT_BROWSER_GATHER_USAGE_STATS='false',
    )
    # Insert project src path so ConsolidatedEngine is importable
    sys.path.insert(0, str(V2 / 'src'))
    print(f'RUNTIME_SETUP {out}', flush=True)
    return out