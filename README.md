# Cambodian Automatic License Plate Recognition

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Demo-FF4B4B?logo=streamlit&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Inference-76B900?logo=nvidia&logoColor=white)

## Project Overview

Cambodian Automatic License Plate Recognition (ALPR) is an
applied computer vision and deep learning research project
designed to recognize Cambodian vehicles and license plates
from images.

The system integrates six specialized neural networks,
geometric image processing, vehicle-plate association and
optical character recognition into a unified inference pipeline.

## Interactive Demo

[![Launch ALPR Demo](https://img.shields.io/badge/Launch-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://glen-definition-gore-late.trycloudflare.com)

The interactive application supports:

- Vehicle image upload and clipboard input.
- Vehicle detection and classification.
- Oriented license plate detection.
- Perspective rectification.
- License plate category classification.
- Registration-number recognition.
- Annotated image visualization.
- Rectified license plate preview.
- JSON and CSV result export.
- GPU acceleration and CPU fallback.
- Light and dark appearance modes.

> The online demo is available during supervised hosting
> sessions through Cloudflare Tunnel.

## Project Motivation

Cambodian license plates present several recognition challenges,
including different plate layouts, registration formats,
vehicle types, perspective distortion and image quality.

This project addresses these challenges through a modular
computer vision pipeline that combines specialized neural
networks with geometric image transformation.

## System Architecture

```mermaid
flowchart TD
    A[Input Vehicle Image] --> B[YOLO26n Vehicle Detection]
    B --> C[Vehicle-Plate Association]
    C --> D[YOLO11n-OBB Plate Detection]
    D --> E[MobileNetV3 Corner Regression]
    E --> F[Perspective Rectification]
    F --> G[YOLO11n Number Localization]
    F --> H[ResNet18 Plate Classification]
    G --> H
    G --> I[SVTRv2-T OCR]
    H --> J[Structured Recognition Result]
    I --> J
    J --> K[Streamlit Application]
```

## Selected Deep Learning Models

| Component | Architecture | Purpose |
|---|---|---|
| Vehicle detection | YOLO26n | Detect and categorize vehicles |
| Plate detection | YOLO11n-OBB | Localize oriented license plates |
| Corner regression | MobileNetV3-Small | Predict four plate corners |
| Number localization | YOLO11n | Locate the registration-number region |
| Plate classification | ResNet18 | Identify the license plate category |
| Text recognition | SVTRv2-T | Recognize registration characters |

## Research Methodology

The project investigates:

- Dataset preparation and annotation refinement.
- Vehicle detection and proposal selection.
- Oriented license plate localization.
- Spatial corner regression.
- Perspective transformation.
- Registration-number localization.
- Plate classification with number-region masking.
- OCR model comparison and evaluation.
- Vehicle-plate association.
- Multi-model GPU inference integration.

## Research Achievements

Reported historical development results:

| Evaluation Metric | Result |
|---|---:|
| CRNN baseline character error rate | 1.9360% |
| Selected SVTRv2-T character error rate | 0.8191% |
| Warm GPU median latency | 200.4 ms |
| Warm GPU p95 latency | 260.4 ms |
| Development images | 177 |
| Complete prediction records | 171/177 (96.61%) |

Prediction completeness is not recognition accuracy.
OCR evaluation partition comparability requires confirmation.
These measurements represent historical development results,
not independent field-test accuracy.

The application has also demonstrated successful local
recognition on State and Custom license plate examples.

For further technical details, see the
[Research Report](RESEARCH_REPORT.md).

## Technical Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Ultralytics |
| Object Detection | YOLO26, YOLO11 |
| Classification | ResNet18, MobileNetV3 |
| OCR | SVTRv2-T |
| Image Processing | OpenCV, NumPy, Pillow |
| GPU Acceleration | NVIDIA CUDA |
| Application | Streamlit |
| Remote Access | Cloudflare Tunnel |
| Version Control | Git, GitHub |

## Project Structure

```text
cambodia-alpr/
├── app/
├── src/
│   └── cambodia_alpr/
├── configs/
├── requirements.txt
├── pyproject.toml
├── run.sh
├── RESEARCH_REPORT.md
└── README.md
```

The repository contains the selected application and inference
source code. Model checkpoints, datasets, historical experiments
and supporting runtime assets are maintained privately.

## Running the Application

The following instructions target the maintainer's existing
Windows development environment.

### Terminal 1 — Local Application

```bash
cd /d/cambodia-alpr
bash run.sh
```

Open: http://127.0.0.1:8506

The launcher reuses the existing Python environment,
model checkpoints and private runtime assets.

### Terminal 2 — Online Demonstration

```bash
cloudflared tunnel --url http://127.0.0.1:8506
```

Copy the generated public HTTPS URL.

### Terminal 3 — Update GitHub Demo URL

Run this whenever Cloudflare generates a new URL:

```bash
cd /d/cambodia-alpr

read -r -p "Enter new Cloudflare URL: " DEMO_URL

if [[ "$DEMO_URL" =~ ^https://[a-z0-9-]+\.trycloudflare\.com$ ]]; then
    sed -i -E "s|https://[a-z0-9-]+\.trycloudflare\.com|$DEMO_URL|g" README.md
    git add README.md &&
    git commit -m "Update live demo URL" &&
    git push origin main
else
    echo "Invalid Cloudflare URL."
fi
```

Keep Terminals 1 and 2 running during online demonstrations.
Terminal 3 can be closed after updating GitHub.

## Limitations

- Authorized model checkpoints and external runtime assets
  are required for inference.
- Standalone installation on a new machine is not supported.
- Online demonstrations depend on the active host computer.
- Independent field-test accuracy remains unverified.
- Recognition results should be reviewed by a human.

## Research Documentation

The project presents the selected research implementation
and its technical achievements for portfolio and educational
purposes.

Detailed historical experiments and supporting evidence
are preserved separately in the private research workspace.

