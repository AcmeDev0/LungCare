# LungCare

**Calibrated, resource-efficient, and uncertainty-aware thoracic CT imaging research for low-resource clinical settings.**

> **Research & Clinical Disclaimer:** LungCare is an academic research prototype and decision-support exploration project. It is **not a medical device**, has **not been clinically validated or approved**, and **must not be used for standalone diagnosis or patient care**.

---

## Abstract

Lung cancer remains a leading cause of cancer mortality worldwide, with late-stage presentation disproportionately affecting patients in low-resource settings where radiology capacity is limited and benign mimics such as tuberculosis complicate screening. Many published medical-imaging prototypes rely on slice-level classification with unverified splits, limited uncertainty quantification, and high compute footprints that do not survive real-world clinical deployment.

**LungCare** is a structured MSc biomedical engineering research initiative focused on turning thoracic CT analysis into a **leakage-free, geometry-preserving, calibrated, and resource-efficient** imaging system. The repository is currently organized into two strictly separated tracks:

1. **Active Research Track — LUNA16 3D Nodule Candidate Classification (`src/luna16/`)**  
   Evaluates resource-efficient 3D convolutional architectures (`3D ResNet-18` reference, compact 3D CNN, and depthwise-separable 3D CNN) on physical-coordinate patches extracted from the official LUNA16 `candidates_V2.csv` dataset under strict **scan-disjoint 10-fold evaluation**, validation-only probability calibration, selective prediction (abstention), scan-clustered uncertainty intervals, and measured hardware efficiency.
2. **Legacy 2D Prototype — Frozen Maintenance Track (`api/`, `scripts/`, `frontend/`)**  
   An earlier 3-class (`benign` / `malignant` / `normal`) 2D EfficientNet-B4 slice classifier trained on IQ-OTH/NCCD JPEG images with temperature scaling, Grad-CAM explainability, FastAPI/ONNX inference backends, and a React/Vite dashboard. Retained for provenance and leakage-audit reference; not extended for the LUNA16 3D research work.

---

## Current Status

| Track | Component | Status |
|---|---|---|
| **LUNA16 3D (Active)** | Official `candidates_V2.csv` & `.mhd/.raw` metadata auditor (`src/luna16/audit.py`, `metadata.py`) | Implemented & tested |
| **LUNA16 3D (Active)** | Exact 3D affine geometry transforms (`src/luna16/geometry.py`) | Implemented & tested |
| **LUNA16 3D (Active)** | Physical-grid preprocessing QC pipeline (`src/luna16/preprocessing_qc.py` & Colab notebook) | Implemented; subset0 QC review pending |
| **LUNA16 3D (Active)** | GitHub Actions CI (`.github/workflows/luna16-ci.yml`) | Configured |
| **LUNA16 3D (Active)** | 3D patch dataset & 3 predeclared architectures (10-fold scan-disjoint CV) | Planned (after preprocessing freeze) |
| **Legacy 2D (Frozen)** | EfficientNet-B4 CT slice model (PyTorch + ONNX), FastAPI backend, React frontend | Prototype only (image-level split, not patient-validated) |
| **Validation** | Multi-site / local hospital validation & ethics approval | Planned |
| **Chest X-ray** | CXR / TB-vs-cancer triage | Not implemented (future phase) |

> **Note on Legacy 2D Metrics:** The existing v2 model report (`models/metrics/ct_v2/test_metrics.json`, `n = 159`) comes from a **stratified image-level split** (`patient_level_split: false`) with no patient IDs available in the manifest. It is documented as a development-stage baseline only—see [AUDIT.md](AUDIT.md) and [LungCare_Repo_Audit.md](LungCare_Repo_Audit.md) for full details and known limitations.

---

## Repository Structure

```text
LungCare/
├── src/luna16/              # Active Track B: 3D geometry, metadata audit, preprocessing QC
├── tests/luna16/            # Unit, synthetic numerical, and notebook sync tests
├── notebooks/               # Self-contained Colab notebooks (subset0 inspection & QC)
├── research/                # Protocol, architecture spec, experiment & QC plans
├── docs/decisions/          # Architecture & methodology decision records (001–004)
├── .github/workflows/       # LUNA16 CI pipeline (Python 3.11, zero-skip QC tests)
├── requirements-luna16.txt  # Minimal Track B dependencies (decoupled from legacy API)
│
├── api/                     # Frozen Track A: FastAPI (PyTorch + ONNX) & Grad-CAM
├── frontend/                # Frozen Track A: React + Vite dashboard
├── scripts/                 # Frozen Track A: 2D training, calibration, export, proxy-group CV
├── splits/                  # Heuristic proxy-group manifests (non-patient-ID)
├── config.py                # Frozen Track A: legacy 2D configuration
├── requirements.txt         # Frozen Track A: full API/training dependencies
│
├── AUDIT.md                 # Formal evidence-based audit of the repository
├── AGENTS.md                # Standing research brief and operating rules
└── README.md
```

---

## Scientific & Engineering Principles

- **Physical coordinates first:** Candidate locations are transformed using the full 3×3 direction matrix, spacing, and origin (`p = o + D S i`)—never treated as raw voxel indices.
- **No data leakage:** Official LUNA16 subsets (`subset0`–`subset9`) define outer folds, with every candidate from a given `seriesuid` strictly isolated to a single partition. Hyperparameter tuning, early stopping, calibration, and abstention thresholds use validation folds only.
- **Fail-closed provenance:** Invalid labels, missing scans, checksum mismatches, and out-of-bounds geometry raise explicit errors. Candidate source-row identity and raw data remain untouched.
- **Honest scope:** LUNA16 candidate classification scores provided proposals (`nodule_candidate` vs. `non_nodule_candidate`). It is **not** pathology-confirmed malignancy diagnosis, end-to-end nodule detection, or an official LUNA16 FROC/CPM submission.
- **Uncertainty & efficiency:** Probability calibration (temperature scaling, Brier, ECE) is evaluated separately from predictive uncertainty and selective coverage-risk. Efficiency claims require measured parameter counts, FLOPs/MACs, peak memory, and documented latency.

---

## Getting Started (Track B — LUNA16 3D)

### Local Setup & Tests

```bash
python -m pip install -r requirements-luna16.txt
```

Run the LUNA16 test suite (Windows PowerShell):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests/luna16 -v
```

Linux / macOS / Codespaces:

```bash
PYTHONPATH=src python -m unittest discover -s tests/luna16 -v
```

### Colab Workflows

- **Download & subset0 inspection:** `notebooks/luna16_download_inspect.ipynb`
- **Physical-grid preprocessing QC:** `notebooks/luna16_preprocessing_qc.ipynb`

Raw CT archives, volumes, candidate CSVs, and checkpoints are stored outside Git and never committed.

---

## Roadmap

1. **Complete LUNA16 Preprocessing QC** — Review subset0 intensity/HU semantics, reference overlays, and boundary policies, then freeze the preprocessing specification.
2. **Controlled 3D Benchmark** — Implement the shared 3D patch dataset and run scan-disjoint 10-fold evaluation across `3D ResNet-18`, compact 3D CNN, and depthwise-separable 3D CNN with scan-clustered bootstrap CIs.
3. **Calibration, Uncertainty & Efficiency** — Add validation-only temperature scaling, selective abstention curves, and hardware-documented compute benchmarks.
4. **Toward Clinical Readiness** — Prepare ethics/data-governance documentation (de-identified schema, NDPA 2023 alignment) for future local hospital validation, radiogenomic/metabolic auxiliary learning (research phase), and TB/confounder differentiation.

---

## Key Documentation

- [AUDIT.md](AUDIT.md) — Evidence-based repository and safety audit
- [research/RESEARCH_PROTOCOL.md](research/RESEARCH_PROTOCOL.md) — LUNA16 3D study design and evaluation safeguards
- [research/EXPERIMENT_PLAN.md](research/EXPERIMENT_PLAN.md) — Predeclared models, calibration, uncertainty, and efficiency protocol
- [research/PREPROCESSING_QC_PLAN.md](research/PREPROCESSING_QC_PLAN.md) — Criteria for freezing 3D preprocessing
- [docs/decisions/](docs/decisions/) — Architectural and methodological decision records

---

## License & Citation

This repository is shared for academic research and portfolio review. No formal license file or peer-reviewed publication citation is assigned yet; please check back or contact the author before reusing code or referencing results.

## Sprint 02 — LUNA16 training

Open [the Sprint 02 Colab notebook](https://colab.research.google.com/github/AcmeDev0/LungCare/blob/sprint-02-training/notebooks/luna16_train_fold.ipynb) and select **T4 GPU**. Run all cells. It tests the pipeline, verifies/reuses candidate/subset ZIPs, streams two subsets into local cache and saves a timestamped engineering pilot into `MyDrive/lungcare_luna16_runs`.

The pilot is sampled and **not a full LUNA16 benchmark**. Full-study mode requires all ten subsets and unfiltered validation/test candidates; the full float32 cache is too large for free Colab. See [Decision 006](docs/decisions/006-sprint02-training-stabilization.md). The existing clinical-style 2D demo is unchanged and isn't clinical-grade.
