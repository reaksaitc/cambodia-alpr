# Cambodian Automatic License Plate Recognition
## Consolidated Research and Technical Report

## Abstract

This research investigates a modular image-based automatic license plate recognition pipeline for Cambodian vehicles. The selected system integrates six specialized neural network models with geometric image processing, vehicle-plate association and structured prediction outputs. Local checkpoint integrity verification and a successful CUDA demonstration establish functional feasibility. Historical evaluation records provide supporting development evidence, while independent generalization and clean-machine reproducibility remain unverified.

## 1. Research Problem and Objectives

The project decomposes license plate recognition into vehicle detection, oriented plate localization, corner prediction, perspective rectification, number-region localization, plate categorization and optical character recognition.

The modular design enables component-level evaluation, model selection and diagnosis of incomplete predictions.

## 2. Dataset and Evaluation Methodology

The research includes historical training and evaluation artifacts and a reported development replay of 177 images.

The vehicle taxonomy contains five categories:

- Bus
- FamilyCar
- Motorcycle
- TukTuk
- VanMiniBus

The retained plate classification model contains a reported 26 categories.

Exact dataset collection conditions, split membership, training sample counts and annotation protocols require confirmation from the original research records.

The development replay is not an independent blind field test.

## 3. Vehicle Detection Research

Selected architecture: YOLO26n.

Checkpoint: update_1024.pt.

The selected checkpoint is associated with the square-input experiment fit_20261208T120829Z_b918076e.

The release uses a specialized vehicle predictor and proposal association mechanism.

The original vc2.pt remains a distinct compatibility checkpoint.

Detailed training metrics and input-shape comparisons are retained in the historical experiment records and require direct extraction before publication.

## 4. Plate Localization and Geometric Rectification

The retained YOLO11n-OBB detector localizes oriented plate regions.

The selected MobileNetV3-Small spatial regression model predicts four plate corners. Its checkpoint is best_epoch_0046.pt, associated with experiment spatial_20261116T144223Z_b8245a6f.

Perspective rectification maps the predicted quadrilateral into a canonical image of 400 by 149 pixels.

The homogeneous transformation is expressed as:

p' ~ H p

where H is a 3 by 3 homography matrix.

The observed implementation checks geometric validity, homography conditioning and projection residuals before producing the rectified plate.

## 5. Number-Region Localization

The retained YOLO11n checkpoint pn_bbx.pt localizes the registration-number region on the rectified plate.

This stage provides the region used for OCR and the mask used during plate category classification.

## 6. Plate Category Classification

The retained ResNet18 checkpoint pc_resnet18_v21_best.pt performs plate category classification.

The observed implementation masks the registration-number region before category prediction, separating category-related visual features from number content.

The original training recipes and complete comparative classification metrics have not been independently established during finalization.

## 7. Optical Character Recognition

The research retains the original CRNN baseline and selects SVTRv2-T for the final release.

The selected checkpoint epoch_0012.pt is associated with fit_20261122T110622Z_2cc95fef.

The selected OCR implementation uses greedy Connectionist Temporal Classification decoding.

Character Error Rate is defined as:

CER = (S + D + I) / N

where S represents substitutions, D deletions, I insertions and N the number of reference characters.

Reported historical CER:

| OCR Model | CER |
|---|---:|
| Original CRNN | 1.9360% |
| SVTRv2-T T1 | 0.8191% |

These measurements require confirmation of their exact evaluation partitions and direct comparability before asserting a relative improvement.

## 8. Final Integrated Pipeline

The selected release integrates:

1. Vehicle image decoding.
2. YOLO26n vehicle detection.
3. Vehicle-plate proposal association.
4. YOLO11n-OBB plate localization.
5. Spatial four-corner regression.
6. Perspective rectification.
7. Registration-number region detection.
8. Plate category classification.
9. SVTRv2-T text recognition.
10. Structured output and visualization.

The local application supports image input, prediction visualization and JSON/CSV export controls.

The existing release engine and its historical runtime dependencies are retained to preserve validated behavior.

## 9. Evaluation and Computational Performance

| Metric | Reported Historical Result |
|---|---:|
| Original OCR CER | 1.9360% |
| Selected OCR CER | 0.8191% |
| GPU warm median latency | 200.4 ms/image |
| GPU warm p95 latency | 260.4 ms/image |
| Development images | 177 |
| Replay passes | 2 |
| Complete prediction records | 171/177 |
| Historical CPU fixtures | 8 |
| Historical Streamlit checks | 24 |

Prediction completeness is not recognition accuracy.

The finalization session separately demonstrated successful recognition on CUDA:0 with annotated imagery and a rectified license plate.

The individual demonstration displayed approximately 2,568 ms recognition latency, excluding model loading. This observation is not directly comparable to the historical warm latency distribution.

No unsupported plate recall or CPU latency estimates are asserted.

## 10. Checkpoint Integrity

Eight selected and compatibility checkpoints were verified against previously recorded SHA-256 values.

- update_1024.pt
- plate.pt
- best_epoch_0046.pt
- pn_bbx.pt
- pc_resnet18_v21_best.pt
- epoch_0012.pt
- vc2.pt
- pn_crnn_best.pt

Checkpoint integrity establishes byte identity against the recorded references. It does not establish data ownership or redistribution rights.

## 11. Error Analysis and Limitations

Relevant system failure modes include:

- Missing vehicle or plate detections.
- Invalid corner geometry.
- Missing registration-number regions.
- Incorrect plate categorization.
- OCR transcription errors.
- Ambiguous vehicle-plate ownership.

These are potential failure categories rather than measured error frequencies.

Independent field accuracy, calibration and performance under specific environmental conditions have not been established.

Full post-migration regression equivalence and export-content verification remain outstanding.

## 12. Research Evidence and Provenance

Historical source locations identified during the research handover include:

- v2/docs/phase6e_revised_ocr_pilots_20261122T110613Z_cad0c32f.md
- v2/releases/image_v1/completion_report.md
- v2/releases/image_v1/release_manifest_runtime.json
- v2/releases/image_v1/release_manifest_v4.json
- v2/experiments/phase4e/frozen_comparison.json
- research_archive/v2_research/experiments/

These records support further examination of training methodology, model selection, evaluation and historical integrity.

Historical quantitative values were obtained through the research handover. Their complete original evaluation tables have not been independently reviewed during finalization.

## 13. Reproducibility

The working local environment uses Python 3.12.9, PyTorch 2.14.0+cu130, Streamlit 1.64.0 and NVIDIA GeForce RTX 4050.

The application is launched through run.ps1 using the existing environment.

Historical manifests remain separate from runtime integrity verification.

A complete standalone source migration and installation on a new machine have not been certified.

## 14. Research Contributions and Conclusion

The project demonstrates experience with multi-model computer vision integration, model selection, geometric transformation, OCR evaluation, checkpoint integrity and application demonstration.

Individual responsibility for training, annotation, experimental design and implementation must be documented according to actual contributions and collaborator attribution.

The existing system provides a working local research demonstration supported by verified model checkpoints and preserved research artifacts.

Further model development is not required for portfolio presentation. Stronger scientific claims and public redistribution require corresponding evidence and authorization.

<!-- CURATED_RESEARCH_EVIDENCE -->

## Research Evidence and Experimental History

The research investigated multiple approaches before selecting
the integrated ALPR pipeline.

The supporting records are organized by technical problem rather
than application version. Original experiment identifiers are
preserved to maintain traceability.

### Experimental investigation areas

| Research area | Recorded investigations |
|---|---|
| Dataset engineering | Annotation policy, taxonomy, cohort preparation and supervision review |
| Vehicle detection | YOLO26 experiments, sampling, input geometry, occlusion and candidate selection |
| Plate localization | Negative sample coverage, foreground balancing and detector comparisons |
| Geometric rectification | Spatial corner regression, oracle diagnostics and content-aware alternatives |
| Number localization | Detector stability, training pilots and failure analysis |
| Plate classification | Region masking, classifier adaptation and comparative evaluation |
| OCR | CRNN, SVTRv2, PARSeq pilots, sampling and supervision repair |
| System integration | Vehicle-plate association, full-image inference and residual error analysis |

### Evidence interpretation

The archived experiment records document investigated approaches.
Their existence does not establish that every candidate improved
performance or was selected for final deployment.

Original results, configurations and reports should be consulted
when interpreting numerical comparisons.

The final selected checkpoints remain unchanged.

### Supporting evidence

- [01 dataset engineering](research/evidence/01_dataset_engineering): 19 evidence files.
- [02 vehicle detection](research/evidence/02_vehicle_detection): 85 evidence files.
- [03 plate localization](research/evidence/03_plate_localization): 45 evidence files.
- [04 geometric rectification](research/evidence/04_geometric_rectification): 23 evidence files.
- [05 number localization](research/evidence/05_number_localization): 15 evidence files.
- [06 plate classification](research/evidence/06_plate_classification): 28 evidence files.
- [07 ocr recognition](research/evidence/07_ocr_recognition): 38 evidence files.
- [08 system integration](research/evidence/08_system_integration): 38 evidence files.
- [09 foundations and provenance](research/evidence/09_foundations_and_provenance): 9 evidence files.

The [evidence index](research/evidence/source_index.csv) records
the original path, curated path and SHA-256 digest of each
supporting artifact.

These files are retained for private research review.
They are not automatically cleared for public redistribution.

Historical manifests retain their original contents and paths.
The complete original archive remains preserved separately.

