"""Model provisioning and verification module for Cambodian ALPR V2.

Verifies the presence and SHA-256 integrity of all six primary model checkpoints
plus legacy compatibility models. Provides a mechanism to download missing weights
from a specified base URL or environment variable, and synchronizes canonical
weights with legacy/manifest expected paths for clean deployment compatibility.
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# Base directory for weights relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"

# SHA-256 manifest for all required model assets
MODEL_MANIFEST = {
    # 6 Primary Selected V2 Pipeline Models
    "vehicle_yolo26n.pt": {
        "sha256": "1074fcd45c3d159a5123dca35c37b76f5342187b4f78d7378efbb1b3e25fde98",
        "description": "Vehicle detection (YOLO26n)",
        "legacy_name": "v2/experiments/vehicle_shape_training_v1/fits/square/fit_20261208T120829Z_b918076e/checkpoints/update_1024.pt"
    },
    "plate_yolo11n_obb.pt": {
        "sha256": "17dac975bffa251bd315855f573b13512b64219eea01b64955d41eaf0ae096a4",
        "description": "Oriented plate detection (YOLO11n-OBB)",
        "legacy_name": "plate.pt"
    },
    "corner_mobilenetv3_spatial.pt": {
        "sha256": "ca26d1dc7050f2af069dc113e7162df78bf831d3c7ae224c195134e5f3753e6d",
        "description": "Corner spatial regression (MobileNetV3-Small)",
        "legacy_name": "v2/experiments/g3_corner_v1/runs/spatial_20261116T144223Z_b8245a6f/checkpoints/best_epoch_0046.pt"
    },
    "pn_region_yolo11n.pt": {
        "sha256": "731ac749ea5a46bac5b8afb340f060ba03e01eac6a3b159945da2a6b3cbe7167",
        "description": "Number-region localization (YOLO11n)",
        "legacy_name": "pn_bbx.pt"
    },
    "pc_resnet18_v21.pt": {
        "sha256": "b0f757bc61b725a1b0215b166445931ae04959c2d95d136bfc238538995c0762",
        "description": "Plate category classification (ResNet18 PC-v2.1)",
        "legacy_name": "pc_resnet18_v21_best.pt"
    },
    "ocr_svtrv2_t.pt": {
        "sha256": "b6338881d236c9d72efc5efaebd6d9437260ff810810a0b3b0d77afd1b50d775",
        "description": "Plate number OCR (SVTRv2-T)",
        "legacy_name": "v2/experiments/ocr_revised_trainer_v1/runs/trainer_20261122T100715Z_109807fb/fits/T1/fit_20261122T110622Z_2cc95fef/checkpoints/epoch_0012.pt"
    },
    # Legacy Compatibility Models (optional)
    "vc2.pt": {
        "sha256": "77b447e3e6e8bf6e13ecf51f70c656b374f01e8fbcaf8dba5d641bb9cd0dd22a",
        "description": "Legacy compatibility vehicle detector (vc2.pt)",
        "legacy_name": "vc2.pt",
        "optional": True
    },
    "pn_crnn_best.pt": {
        "sha256": "2f4680b8d0e555ac9af215b73ebcccff705635b45b2f780f20d1aef58acd786d",
        "description": "Original CRNN OCR Model (Legacy fallback)",
        "legacy_name": "pn_crnn_best.pt",
        "optional": True
    }
}

def verify_file_sha256(filepath: Path, expected_sha256: str) -> bool:
    """Verify SHA-256 hash of a file."""
    if not filepath.exists():
        return False
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest() == expected_sha256

def provision_models(download_base_url: str = None) -> bool:
    """Check all model assets. Download if missing and URL provided.
    Synchronizes canonical weights/ with legacy/manifest expected paths.
    """
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True
    base_url = download_base_url or os.environ.get("MODEL_DOWNLOAD_BASE_URL")

    for filename, info in MODEL_MANIFEST.items():
        target_path = WEIGHTS_DIR / filename
        if info.get("optional") and not target_path.exists():
            legacy_path = PROJECT_ROOT / info["legacy_name"]
            if not verify_file_sha256(legacy_path, info["sha256"]):
                print(f"[OPTIONAL] {filename} not present — skipped (legacy compatibility model).")
                continue

        expected_hash = info["sha256"]

        # 1. Ensure canonical weight exists in weights/
        if not verify_file_sha256(target_path, expected_hash):
            legacy_path = PROJECT_ROOT / info["legacy_name"]
            if verify_file_sha256(legacy_path, expected_hash):
                print(f"[COPY] Syncing {filename} from legacy path...")
                target_path.write_bytes(legacy_path.read_bytes())
            elif base_url:
                url = f"{base_url.rstrip('/')}/{filename}"
                print(f"Downloading from {url}...")
                try:
                    urllib.request.urlretrieve(url, target_path)
                    if not verify_file_sha256(target_path, expected_hash):
                        print(f"[ERROR] SHA-256 mismatch after downloading {filename}")
                        all_ok = False
                except Exception as e:
                    print(f"[ERROR] Download failed: {e}")
                    all_ok = False
            else:
                if not info.get("optional"):
                    print(f"[MISSING/CORRUPT] {filename} ({info['description']})")
                    all_ok = False
                continue

        # 2. Ensure legacy/manifest path (expected by ReleaseEngine / verify_assets) exists and syncs from weights/
        if verify_file_sha256(target_path, expected_hash):
            legacy_path = PROJECT_ROOT / info["legacy_name"]
            if not verify_file_sha256(legacy_path, expected_hash):
                legacy_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"[SYNC] Populating legacy path {info['legacy_name']} from {filename}...")
                legacy_path.write_bytes(target_path.read_bytes())
            print(f"[OK] Verified {filename} and legacy path")

    return all_ok

if __name__ == "__main__":
    success = provision_models()
    if not success:
        print("\nSome model checkpoints are missing or invalid. Set MODEL_DOWNLOAD_BASE_URL to auto-download.")
        sys.exit(1)
    else:
        print("\nAll model checkpoints successfully verified!")
