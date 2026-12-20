"""Explicit build-time generator for production runtime manifest (release_manifest_runtime.json).
Preserves known model hashes, verifies asset existence, rejects missing required assets,
and never regenerates expected hashes automatically during application startup.
"""
from pathlib import Path
import hashlib
import json
import ast

HERE = Path(__file__).resolve().parent
V2 = HERE.parents[1]
ROOT = V2.parent

KNOWN_HASHES = {
    "pc_resnet18_v21_best.pt": "b0f757bc61b725a1b0215b166445931ae04959c2d95d136bfc238538995c0762",
    "plate.pt": "17dac975bffa251bd315855f573b13512b64219eea01b64955d41eaf0ae096a4",
    "pn_bbx.pt": "731ac749ea5a46bac5b8afb340f060ba03e01eac6a3b159945da2a6b3cbe7167",
    "vc2.pt": "77b447e3e6e8bf6e13ecf51f70c656b374f01e8fbcaf8dba5d641bb9cd0dd22a",
    "pn_crnn_best.pt": "2f4680b8d0e555ac9af215b73ebcccff705635b45b2f780f20d1aef58acd786d",
    "v2/experiments/vehicle_shape_training_v1/fits/square/fit_20261208T120829Z_b918076e/checkpoints/update_1024.pt": "1074fcd45c3d159a5123dca35c37b76f5342187b4f78d7378efbb1b3e25fde98",
    "v2/experiments/ocr_revised_trainer_v1/runs/trainer_20261122T100715Z_109807fb/fits/T1/fit_20261122T110622Z_2cc95fef/checkpoints/epoch_0012.pt": "b6338881d236c9d72efc5efaebd6d9437260ff810810a0b3b0d77afd1b50d775",
    "v2/experiments/g3_corner_v1/runs/spatial_20261116T144223Z_b8245a6f/checkpoints/best_epoch_0046.pt": "ca26d1dc7050f2af069dc113e7162df78bf831d3c7ae224c195134e5f3753e6d",
}

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def entry(path):
    rel = path.relative_to(ROOT).as_posix()
    h = sha(path)
    if rel in KNOWN_HASHES and h != KNOWN_HASHES[rel]:
        raise ValueError(f"Hash mismatch for known asset {rel}: expected {KNOWN_HASHES[rel]}, got {h}")
    return {'path': rel, 'bytes': path.stat().st_size, 'sha256': h}

def main():
    print("Generating production runtime manifest (release_manifest_runtime.json)...")

    # Collect core runtime asset paths
    paths = set()

    # Primary model checkpoints & compatibility checkpoints
    model_files = [
        ROOT / "pc_resnet18_v21_best.pt",
        ROOT / "plate.pt",
        ROOT / "pn_bbx.pt",
        ROOT / "vc2.pt",
        ROOT / "pn_crnn_best.pt",
        V2 / "experiments/vehicle_shape_training_v1/fits/square/fit_20261208T120829Z_b918076e/checkpoints/update_1024.pt",
        V2 / "experiments/ocr_revised_trainer_v1/runs/trainer_20261122T100715Z_109807fb/fits/T1/fit_20261122T110622Z_2cc95fef/checkpoints/epoch_0012.pt",
        V2 / "experiments/g3_corner_v1/runs/spatial_20261116T144223Z_b8245a6f/checkpoints/best_epoch_0046.pt"
    ]
    for p in model_files:
        if not p.is_file():
            raise FileNotFoundError(f"Required model checkpoint missing: {p}")
        paths.add(p)

    # Association policy & reader
    paths.add(V2 / "experiments/association_v1/policy.py")
    paths.add(V2 / "experiments/vehicle_association_square_v1/policy.py")
    paths.add(V2 / "experiments/vehicle_reader_preflight_v1/reader.py")
    paths.add(V2 / "experiments/vehicle_selection_recovery_v1/policy.py")

    # Configs
    for config_name in [
        "geometry_experiment.json",
        "image_application_v1.json",
        "image_application_v2.json",
        "image_application_v3.json",
        "ocr_adaptation_pilot_v1.json",
        "pc_mask_sensitivity_v1.json",
        "project_paths.json",
        "rebuild_corner_spatial_pilot_v1.json"
    ]:
        p = V2 / "configs" / config_name
        if not p.is_file():
            raise FileNotFoundError(f"Required config missing: {p}")
        paths.add(p)

    # alpr source files
    for p in (V2 / "src/alpr").glob("*.py"):
        paths.add(p)

    # release scripts & app files
    for p in HERE.glob("*.py"):
        paths.add(p)
    for name in ["example.json", "preservation_manifest.json"]:
        p = HERE / name
        if p.is_file():
            paths.add(p)

    # OpenOCR source files
    ocr_source = V2 / "experiments/ocr_revised_protocol_v1/runs/preparation_20261122T093501Z_9a5ad063/inspection/source_exact"
    if ocr_source.is_dir():
        for p in ocr_source.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".yml", ".yaml", ".txt") and "__pycache__" not in p.parts:
                paths.add(p)

    # Ultralytics runtime files
    ultralytics_dir = V2 / ".venv-gpu/Lib/site-packages/ultralytics"
    if ultralytics_dir.is_dir():
        for sub in [
            Path("nn/tasks.py"),
            Path("nn/modules/head.py"),
            Path("nn/modules/block.py"),
            Path("nn/modules/conv.py"),
            Path("utils/nms.py"),
            Path("utils/ops.py"),
            Path("cfg/models/26/yolo26.yaml")
        ]:
            p = ultralytics_dir / sub
            if p.is_file():
                paths.add(p)

    assets = sorted([entry(p) for p in paths], key=lambda x: x['path'])

    manifest = {
        "release_id": "cambodia_image_runtime_v1",
        "scope": "production_runtime_inference",
        "selected": {
            "vehicle": {
                "path": "v2/experiments/vehicle_shape_training_v1/fits/square/fit_20261208T120829Z_b918076e/checkpoints/update_1024.pt",
                "sha256": "1074fcd45c3d159a5123dca35c37b76f5342187b4f78d7378efbb1b3e25fde98"
            },
            "plate": {
                "path": "plate.pt",
                "sha256": "17dac975bffa251bd315855f573b13512b64219eea01b64955d41eaf0ae096a4"
            },
            "number_region": {
                "path": "pn_bbx.pt",
                "sha256": "731ac749ea5a46bac5b8afb340f060ba03e01eac6a3b159945da2a6b3cbe7167"
            },
            "plate_category": {
                "path": "pc_resnet18_v21_best.pt",
                "sha256": "b0f757bc61b725a1b0215b166445931ae04959c2d95d136bfc238538995c0762"
            },
            "ocr": {
                "path": "v2/experiments/ocr_revised_trainer_v1/runs/trainer_20261122T100715Z_109807fb/fits/T1/fit_20261122T110622Z_2cc95fef/checkpoints/epoch_0012.pt",
                "sha256": "b6338881d236c9d72efc5efaebd6d9437260ff810810a0b3b0d77afd1b50d775"
            },
            "corners": {
                "path": "v2/experiments/g3_corner_v1/runs/spatial_20261116T144223Z_b8245a6f/checkpoints/best_epoch_0046.pt",
                "sha256": "ca26d1dc7050f2af069dc113e7162df78bf831d3c7ae224c195134e5f3753e6d"
            },
            "compatibility": {
                "vc2.pt": {"path": "vc2.pt", "sha256": "77b447e3e6e8bf6e13ecf51f70c656b374f01e8fbcaf8dba5d641bb9cd0dd22a"},
                "pn_crnn_best.pt": {"path": "pn_crnn_best.pt", "sha256": "2f4680b8d0e555ac9af215b73ebcccff705635b45b2f780f20d1aef58acd786d"}
            }
        },
        "assets": assets
    }

    out_path = HERE / "release_manifest_runtime.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Successfully generated {out_path.relative_to(ROOT)} with {len(assets)} runtime assets.")

if __name__ == "__main__":
    main()
