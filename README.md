# Cambodian Automatic License Plate Recognition

An applied computer vision and multi-stage deep learning research project for Cambodian vehicles and license plates.

## System Architecture

```mermaid
flowchart TD
    A[Input Image] --> B[YOLO26n Vehicle Detection]
    B --> C[YOLO11n-OBB Plate Detection]
    C --> D[MobileNetV3 Corner Regression]
    D --> E[Perspective Rectification]
    E --> F[YOLO11n Number Localization]
    F --> G[ResNet18 Plate Classification]
    F --> H[SVTRv2 OCR]
    G --> I[Recognition Result]
    H --> I
```

## Technical Stack

Python, PyTorch, YOLO26, YOLO11, MobileNetV3,
ResNet18, SVTRv2, CRNN, OpenCV, CUDA and Streamlit.

## Research Scope

- Vehicle detection and annotation refinement
- Oriented license plate localization
- Spatial corner regression and perspective transformation
- Registration-number region localization
- Plate category classification
- Optical character recognition
- Vehicle-plate association
- Multi-model GPU inference integration

## Research Results

Reported historical development results:

| Metric | Result |
|---|---:|
| Original OCR CER | 1.9360% |
| Selected OCR CER | 0.8191% |
| Warm GPU median latency | 200.4 ms |
| Warm GPU p95 latency | 260.4 ms |
| Complete development predictions | 171/177 |

These are historical development measurements, not
independent field-test accuracy. Exact evaluation
partition comparability remains subject to review.

## Research Documentation

See [Research Report](RESEARCH_REPORT.md).

The private research collection contains 300 curated
supporting artifacts organized into nine categories.

## Repository Status

This repository is a research portfolio presentation.

The functional inference implementation, model checkpoints
and private research archives are maintained separately.

Source code, datasets and checkpoints are not included
pending redistribution permission and dependency review.

Standalone installation is not currently supported.

## Interactive Live Demo

[![Launch ALPR Demo](https://img.shields.io/badge/Launch-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://glen-definition-gore-late.trycloudflare.com)

Experience the Cambodian ALPR system through an interactive
Streamlit application with GPU-accelerated inference.

> **Availability:** The demonstration is locally hosted through
> Cloudflare Tunnel and available during supervised sessions.
> The temporary URL may change when the tunnel restarts.


## Local Execution and Remote Demo

### 1. Start Streamlit (Git Bash — Terminal 1)

```bash
cd /d/model_consolidated

export PYTHONPATH="$(cygpath -w "$PWD/src");$(cygpath -w "$PWD/app");$(cygpath -w "$PWD")"
export ALPR_PRODUCTION_RUNTIME=1
export YOLO_AUTOINSTALL=false
export YOLO_OFFLINE=true
export HF_HUB_OFFLINE=1

./.venv/Scripts/python.exe -m streamlit run app/app.py --server.port 8506 --server.address 127.0.0.1 --server.maxUploadSize 20 --browser.gatherUsageStats false
```

Local application: http://127.0.0.1:8506

### 2. Start Cloudflare Tunnel (Git Bash — Terminal 2)

```bash
cloudflared tunnel --url http://127.0.0.1:8506
```

Copy the generated public HTTPS URL to access the application remotely.

### 3. Update the GitHub Live Demo URL

```bash
cd /d/cambodia-alpr

read -r -p "Enter new Cloudflare URL: " DEMO_URL

if [[ "$DEMO_URL" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
    sed -i -E "s|https://[a-z0-9-]+\.trycloudflare\.com|$DEMO_URL|g" README.md
    git add README.md
    git commit -m "Update active live demo URL"
    git push origin main
else
    echo "Invalid Cloudflare URL."
fi
```

### Hosting Notes

- Keep both terminals running during demonstrations.
- The laptop must remain awake and connected to the internet.
- Restarting Cloudflare generates a new temporary URL.
- No PowerShell activation is required.
- These commands target the original Windows working environment.
- Authorized model checkpoints and runtime dependencies are required.
- Remote access is intended for supervised demonstrations.

