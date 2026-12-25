#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

export ALPR_ASSET_ROOT="${ALPR_ASSET_ROOT:-D:/model_consolidated}"
export PYTHONPATH="$(cygpath -w "$PWD/src");$(cygpath -w "$PWD/app");$(cygpath -w "$PWD")"

export ALPR_PRODUCTION_RUNTIME=1
export YOLO_AUTOINSTALL=false
export YOLO_OFFLINE=true
export HF_HUB_OFFLINE=1

/d/model_consolidated/.venv/Scripts/python.exe \
    -m streamlit run app/app.py \
    --server.port 8506 \
    --server.address 127.0.0.1 \
    --server.maxUploadSize 20 \
    --browser.gatherUsageStats false
