# LungCare audit

**Status:** Draft for user acceptance. This audit is an evidence review, not a clinical validation.
**Audit date:** 2026-12-09
**Checkout:** `cc74a06`

Only this new audit file was created. The pre-existing untracked `AGENTS.md` and
`LungCare_Repo_Audit.md` were not changed. Code, datasets, and model artifacts
were not modified. No experiment was run and no external dataset was downloaded.

## Executive summary

The repository contains a working research prototype for **image-level
classification of CT JPEG slices** into benign, malignant, and normal classes.
The checked-in pipeline creates a stratified image-level split, explicitly
records `patient_level_split: false`, and checks exact SHA-256 duplicates; it
does not establish patient-independent evaluation. The reported v2 test
performance therefore describes this split only and must not be interpreted as
patient-level or external generalisation.

The current local v2 report records macro one-vs-rest AUC 0.951, accuracy
0.868, macro F1 0.775, malignant sensitivity 79/82 (0.963), and benign recall
10/16 (0.625). These are existing reported results, not independently
reproduced in this audit. The evaluation set has only 16 benign images, and the
patient identities and independence of images across splits are unavailable.
No patient-level result can be calculated from the available manifest.

The FastAPI and ONNX paths accept individual images and DICOM files, but neither
implements nodule localisation, full-volume analysis, OOD detection, or
abstention. DICOM pixels are converted with a fixed lung window, irrespective
of the input window tags. Local `Data/xray/train` and `Data/xray/val` folders
contain no files, so the repository does not currently substantiate an X-ray
model claim. The `.docx` charter and technical guide describe planned,
aspirational, or unsupported capabilities and should not be treated as evidence
that those activities or validations occurred.

## Evidence and ratings

Ratings mean: **PASS** = implemented and supported by inspectable evidence;
**RISK** = partial, limited, or not sufficiently evidenced; **FAIL** = the
required property is absent or contradicted by the implementation.

### 1. Data, leakage, and generalisation

| Check | Rating | Evidence and finding |
|---|---|---|
| Patient-level train/validation/test split | **FAIL** | `scripts/dataset/create_final_split.py:91-121` stratifies individual image records with `train_test_split`; its saved summary explicitly says `"stratified image-level split"` and `patient_level_split: false` (`:214-241`). The split manifest contains filename/class/split/hash/path columns, but no patient or study identifier (`models/metrics/dataset/final_split_manifest_ct.csv:1`). The existing summary gives 1,054 images (737/158/159), not independent patients (`models/metrics/dataset/final_split_summary_ct.json:1-41`). |
| Patient IDs available; unique patients and class balance per patient | **FAIL** | No patient identifier appears in the final split manifest schema (`scripts/dataset/create_final_split.py:256-271`). Patient counts and per-patient class balance cannot be derived from this data. The recollected IQ-OTH/NCCD patient count/class breakdown in the earlier audit remains **unverified**; verify against the dataset's primary documentation and original metadata before citing it. |
| Exact duplicate prevention between final splits | **PASS, narrow scope** | The split builder hashes source bytes and rejects a repeated SHA-256 before splitting, then checks pairwise split hash intersections (`scripts/dataset/create_final_split.py:76-91`, `:175-211`). The split summary records `exact_duplicate_leakage: false` (`models/metrics/dataset/final_split_summary_ct.json:37-40`). This does not establish patient independence. |
| Near-duplicate/adjacent-slice leakage | **RISK** | The final split builder only performs exact-byte hashing (`scripts/dataset/create_final_split.py:76-91`); it contains no perceptual-hash or patient-grouping stage. The previous audit reports adjacent filenames and same-class neighboring images across splits, but notes that this is suggestive rather than proof of same-patient leakage. A controlled perceptual/embedding similarity check and verified grouping metadata remain outstanding. |
| Dataset origin, scanner/site diversity, and domain shift | **RISK** | The pipeline consumes JPG/PNG image folders (`scripts/dataset/create_final_split.py:25-26`, `:55-70`) and the split manifest has no scanner, site, acquisition, or patient metadata (`:256-271`). The single-centre/single-scanner characterization and the remembered dataset size are not established by this code; verify with dataset documentation. Current evidence cannot support cross-site or cross-scanner generalisation. |
| Data and split counts | **PASS, image-level only** | Current local split folders count to 737 train, 158 validation, and 159 test images with class counts matching the saved summary. The summary describes seed 42 and 70/15/15 proportions, but not patient-level partitioning (`models/metrics/dataset/final_split_summary_ct.json:1-41`). |
| Input fidelity and preprocessing | **RISK** | V2 training and calibration operate on RGB folder images with `Resize(256)`, `CenterCrop(224)`, and ImageNet normalization (`scripts/training/train_ct_v2.py:42-78`; `scripts/calibration/calibrate_ct_v2.py:50-70`). The available JPGs do not preserve or document Hounsfield units, pixel spacing, slice thickness, or acquisition window. This is not a validated CT-volume/HU preprocessing pipeline. |
| Augmentation realism | **RISK** | Training uses horizontal flip, rotation, affine shifts/scales, and brightness/contrast jitter (`scripts/training/train_ct_v2.py:42-67`). There is no documented clinical validation of these transformations; horizontal flipping in particular needs a stated justification and laterality-sensitive review. |

### 2. Modelling, evaluation, and calibration

| Check | Rating | Evidence and finding |
|---|---|---|
| Model task matches clinical intent | **FAIL** | V2 trains an EfficientNet-B4 classifier on individual images and outputs three classes (`scripts/training/train_ct_v2.py:27-32`, `:93-110`). The server accepts a single image and returns a class (`api/server.py:568-684`; `api/server_onnx.py:680-776`). There is no nodule detector, segmentation, nodule-level risk model, or full CT-volume model. |
| Existing v2 headline metrics | **RISK** | The local test report records macro ROC-AUC 0.951, accuracy 0.868, macro F1 0.775, malignant sensitivity 79/82, and benign recall 10/16 (`models/metrics/ct_v2/test_metrics.json:1-65`). Its test support is 159 images and its split summary says image-level (`models/metrics/dataset/final_split_summary_ct.json:1-41`). These numbers were not rerun here and do not estimate patient-independent performance. |
| AUC definition and uncertainty intervals | **RISK** | V2 computes a macro-averaged one-vs-rest ROC-AUC (`scripts/training/train_ct_v2.py:380-397`). The saved v2 metrics JSON contains a point estimate, not confidence intervals. The confidence intervals in `LungCare_Repo_Audit.md` are prior audit calculations and were not regenerated in this pass. |
| Benign class performance | **FAIL** | The existing image-level test report has benign recall 10/16 = 0.625 and benign precision 0.435 (`models/metrics/ct_v2/test_metrics.json:8-17`). This small support and unknown patient count do not justify reliable benign-vs-normal discrimination. |
| Malignant sensitivity at a specified operating point | **RISK** | The reported v2 0.963 sensitivity is argmax multiclass sensitivity, not sensitivity at a pre-specified clinical specificity (`scripts/training/train_ct_v2.py:403-430`; test report `models/metrics/ct_v2/test_metrics.json:53-62`). No clinically motivated operating point is established. |
| Threshold selection | **RISK** | The legacy `scripts/evaluate.py` loads a v1 model and validation images (`:49-50`) and writes a malignant threshold sweep (`:350-426`); it does not demonstrate a locked, patient-level threshold-selection protocol. V2 inference uses calibrated softmax argmax (`api/server.py:617-650`; `api/server_onnx.py:577-601`). |
| Calibration procedure | **RISK** | V2 temperature is fitted by minimizing validation cross-entropy (`scripts/calibration/calibrate_ct_v2.py:225-276`), then the script also collects test logits and records before/after test NLL, Brier, and ECE (`:227-238`, `:280-307`). The temperature is not fitted on test data, but test metrics are exposed by the calibration run and must remain reporting-only. The existing calibration report shows test ECE 0.0589 to 0.0436 and Brier 0.2012 to 0.1912 (`models/calibration/ct_v2_temperature.json`); these small-sample estimates are not evidence of external calibration. |
| Explainability availability and validation | **RISK** | Grad-CAM is exposed by the PyTorch API (`api/server.py:693-771`) and images exist under `models/metrics/gradcam/`. The prior audit visually reviewed a small sample and reported table/corner attention in benign and normal examples. No quantitative lung/nodule-overlap or localization validation was found; Grad-CAM is not proof of clinical reasoning. |
| Reproducible training and experiment metadata | **RISK** | V2 seeds Python, NumPy, and Torch (`scripts/training/train_ct_v2.py:35-39`) but does not set deterministic cuDNN behavior there. It writes training history and test metrics, but those outputs do not record a complete config, split-file hash, or git hash (`:674-783`). The separate `config.py` seed helper sets deterministic cuDNN flags (`config.py:276-297`) but the v2 trainer does not use it. |
| Legacy evaluator validity and relevance | **RISK** | `scripts/evaluate.py` is a separate v1 evaluator: it loads `data/ct/val` and `models/export/lung_cancer_ct.pth` (`:49-50`), reports validation metrics and sweeps thresholds (`:275-284`, `:350-426`). Do not combine its outputs with v2 test results or treat its threshold table as a v2 test evaluation. |

### 3. Claims versus implementation

| Check | Rating | Evidence and finding |
|---|---|---|
| Chest X-ray capability | **FAIL** | `config.py` defines an X-ray path and supported-modality label (`:42-44`), and the legacy generic `scripts/train.py` accepts `ct`, `xray`, or `both` (`:603-609`). However, local `Data/xray/train` and `Data/xray/val` contain zero files, and no X-ray model artifact or X-ray evaluation was identified. The inspected v2 trainer and both current inference APIs are CT-specific. Configuration or generic legacy code is not evidence of an X-ray model. |
| DICOM and image input claims | **RISK** | Both APIs accept uploads and have a 50 MB limit (`api/server.py:568-596`; `api/server_onnx.py:680-718`). This is single-image inference, not validated full-study DICOM processing. DICOM is detected by filename suffix (`server.py:587-594`; `server_onnx.py:705-718`). |
| Charter and technical-guide claims | **FAIL as evidence of completion** | `docs/LCD_AI_Project_Charter.docx` describes CT and X-ray clinical deployment, target sensitivities/AUCs, a 500-case prospective validation, a clinical pilot, and regulatory work (sections “Project Overview,” “Objectives & Success Criteria,” and “Definition of Done”). These are charter objectives/assumptions, not verified results. `docs/Lung_Cancer_Detector_Technical_Guide.docx` describes CT and X-ray models, clinical metrics, lowered malignant thresholds, dataset counts, and clinical recommendations (sections “Key System Metrics,” “Data Requirements,” “Class Imbalance Handling,” “Clinical Use Guidelines,” and “Minimum Acceptable Performance Thresholds”). Several conflict with the current code: no X-ray files/model, v2 argmax rather than its documented 0.35 override, no patient-level validation, and no prospective clinical validation. |
| README positioning | **RISK** | The README correctly says the system is not clinically validated (`README.md:18-19`) and describes image-level classification (`:50-75`). It also contains historical class-order and weighted-loss material (`:165-207`) that should be reconciled with current code before using it as a definitive technical specification. |
| Truthful current claim | **PASS with strict limits** | “A research prototype that classifies individual IQ-OTH/NCCD-style CT JPG images into benign, malignant, or normal classes; current reported metrics are from a small image-level split and are not patient-independent, external, prospective, or clinical validation.” Do not claim X-ray capability, nodule localization, patient-level risk, diagnostic performance, clinical readiness, or validated generalisation. |

### 4. API and deployment engineering

| Check | Rating | Evidence and finding |
|---|---|---|
| Class order alignment | **PASS** | V2 trainer defines `benign`, `malignant`, `normal` and checks `ImageFolder.class_to_idx` (`scripts/training/train_ct_v2.py:27-32`, `:129-133`). PyTorch and ONNX APIs define the same order (`api/server.py:82-92`; `api/server_onnx.py:91-102`). Preserve this invariant if retraining. |
| DICOM pixel conversion and windowing | **FAIL** | Both APIs apply a fixed centre -600 / width 1500 after rescale slope/intercept (`api/server.py:295-342`; `api/server_onnx.py:416-468`). They do not use DICOM window tags, despite guide statements that imply configurable/window-aware handling. This also cannot be assumed equivalent to unknown-window JPG training inputs. |
| DICOM modality/orientation/frame handling | **RISK** | The code reads `pixel_array` and applies a 2D conversion; the reviewed path does not explicitly handle MONOCHROME1 inversion, multi-frame selection, orientation, or robust modality checks (`api/server.py:295-342`; `api/server_onnx.py:416-468`). |
| DICOM de-identification | **FAIL** | No tag-stripping or DICOM anonymization step exists in the upload/inference paths (`api/server.py:295-342`, `:568-596`; `api/server_onnx.py:416-480`, `:680-718`). Do not pass identifiable DICOM to this prototype. |
| Input validation and OOD rejection | **FAIL** | The APIs validate empty/oversize uploads and catch some decoding failures (`api/server.py:573-607`; `api/server_onnx.py:689-738`), but any decodable image can proceed to classifier inference. There is no chest-image validation, distribution-shift detector, or abstention. |
| Safe decision output | **FAIL** | Both APIs always return the highest-probability class; “normal” maps to `ROUTINE_REVIEW` (`api/server.py:434-464`, `:640-684`; `api/server_onnx.py:515-546`, `:577-601`, `:754-776`). The output is not a calibrated clinical risk category and can encourage false reassurance. |
| Model loading and version information | **RISK** | Model loading is cached and class metadata is checked in the PyTorch API (`api/server.py:154-198`); ONNX session loading is cached (`api/server_onnx.py:258-286`). API version strings are hard-coded, with no immutable model/checkpoint digest in returned metadata (`server.py:510-556`; `server_onnx.py:648-669`). |
| Error handling and logging | **RISK** | Inference failures are logged and surfaced as HTTP errors. In contrast, calibration-file load failures are caught broadly and silently fall back to temperature 1.0 in the APIs (`api/server.py:214-253`; `api/server_onnx.py:214-251`), which can return a success-shaped response with different probability behavior. Prediction logs include class/confidence/time but no explicit PHI; there is no governed audit trail (`server_onnx.py:760-767`; equivalent PyTorch logging at `server.py:663-671`). |
| CORS/authentication/transport | **FAIL** | Both API implementations allow every origin while enabling credentials (`api/server.py:118-125`; `api/server_onnx.py:127-134`). No authentication is implemented in these files. HTTPS is deployment-dependent and not configured here. |
| Runtime and CPU latency | **RISK** | ONNX pins CPU execution to one intra/inter-op thread (`api/server_onnx.py:268-284`), but no reproducible latency benchmark or hardware context is recorded. Do not claim the charter's sub-300 ms target without measurement. |
| Tests, packaging, and deployment | **FAIL** | The repository `tests` directory is empty. No Dockerfile was found at repository root; `requirements.txt` uses minimum-version ranges rather than a lock file. The documents' security/load-test and clinical-pilot goals are not implementation evidence. |

## Prioritised actions after audit acceptance

1. **Freeze the audit scope and agree on the truthful claims above.** Do not alter the existing implementation until this audit is accepted.
2. **Resolve whether a valid patient grouping can be recovered.** Inspect original dataset metadata/documentation and filenames with a documented protocol. Do not present filename blocks or embedding clusters as verified patient IDs. If no defensible grouping exists, state that patient-level reevaluation is impossible on this dataset and plan an independent dataset.
3. **Define an evaluation protocol before running models.** Keep an untouched test set; specify patient/group-level split rules, primary endpoint, operating point, confidence intervals, and calibration metrics in advance. Treat the current v2 figures as development-only.
4. **Reconcile claims and documentation.** Mark unimplemented X-ray, clinical-validation, pilot, and regulatory statements as plans; remove or clearly label historical/unsupported performance and threshold claims.
5. **Address the highest-risk input/output issues before any external use.** Match DICOM processing to a defined modality and protocol; handle required photometric/frame semantics; reject unsupported inputs; avoid routine/normal reassurance; add an explicit abstain/referral pathway only after its thresholds are validated. Restrict CORS, add authentication and safe deployment transport, and fail visibly on missing/invalid calibration.
6. **Create reproducibility and safety tests.** Pin the experiment environment, record code/data/split hashes and configuration, test class-order and train/server preprocessing parity, add DICOM edge cases, and measure CPU latency on stated hardware.
7. **Only after the baseline and data rights are understood**, consider external nodule-level datasets and biology tasks. Verify dataset counts, labels, access terms, and primary-source references before downloads or claims; ask before large downloads or access-agreement actions.

## Items not verified in this audit

- The IQ-OTH/NCCD primary documentation for patient count, class-level patient counts, scanner/site details, and whether reliable patient identifiers can be recovered.
- New patient-level metrics, confidence intervals, group-level calibration, shortcut probes, or a full perceptual near-duplicate analysis. None was run.
- Prospective clinical performance, clinician reader-study outcomes, ethics approval, regulatory status, security/load-test outcomes, and clinical deployment.
- The exact provenance/licensing of every local dataset and model artifact.
- Whether the charter/guide statements were once approved plans or completed deliverables; document wording alone cannot establish completion.

**Decision gate:** Please review and accept this audit before code, data, documentation (other than this new audit), or model changes begin. The next phase is the leakage-free reevaluation, but it should not start until this audit is accepted and a defensible patient/grouping strategy is established.
