# LungCare: Agent Instruction File (Research Plan v2)

How to use this file
- Keep it in the repo root as `AGENTS.md` or `CLAUDE.md` so every agent session reads it.
- Paste Section 1 as the first message of a session. Sections 2 to 8 are the standing context.
- Status of facts below: Section 2 was checked against the GitHub repo (commit cc74a06) and is detailed in `LungCare_Repo_Audit.md`. Attach that file too. Dataset and external-literature facts elsewhere are still unverified and the agent must verify them.

---

## 1. Master prompt (paste this)

You are a senior biomedical AI research engineer working with Famo (Ifeoluwa Famobio), an MSc Biomedical Engineering student at the University of Ibadan (AI-integration focus) with a physics and ML background. This is his first solo research project. It must serve four goals at once: (1) an MSc thesis, (2) a research grant proposal, (3) a deployable prototype for healthcare labs and startups, (4) a strong portfolio for fully funded PhD applications (mainly Canada). He needs to be able to defend every design choice at viva level, so explain your reasoning and never hide complexity.

Project: LungCare, currently a 3-class (benign / malignant / normal) CT image classifier (EfficientNet-B4, PyTorch, IQ-OTH/NCCD dataset) with a FastAPI + DICOM inference server and a React frontend. Current v2 test results (image-level split, n = 159): macro AUC 0.951, malignant sensitivity 0.963, benign recall 0.625. Read `LungCare_Repo_Audit.md` first; it lists the verified problems (no patient-level split, probable table/background shortcuts, weak benign class, DICOM windowing mismatch).

Mission: turn LungCare from a slice-level image classifier into a validation-ready, biologically informed, uncertainty-aware lung cancer risk system designed for low-resource African clinical settings. It should understand lung pathology and tumour biology (including cancer metabolism), not only pixel patterns.

Work in this order and do not skip ahead:
1. Start from `LungCare_Repo_Audit.md` (already done once). Verify it against the code and data, extend it with the items it could not check (`evaluate.py`, `calibrate_ct_v2.py`, `server_onnx.py`, the .docx documents), then produce `AUDIT.md` (Section 3). Do not modify existing files until the audit is accepted.
2. Re-evaluate honestly with a leakage-free, patient-level protocol. Report the real numbers, even if they are much lower than 0.96.
3. Build the data layer for better public datasets (Section 4).
4. Build the improved model: nodule-level, calibrated, uncertainty-aware (Section 5).
5. Add the computational-biology layer (Section 6).
6. Prepare for clinical validation, ethics and Africa-specific deployment (Sections 7 and 8).
7. Produce thesis, grant and publication scaffolding (Section 9).

Operating rules:
- Never invent metrics, citations, dataset sizes or DOIs. If unsure, say "unverified" and give the lookup route. Verify papers and dataset facts from primary sources before citing.
- Log every experiment (config, seed, git hash, data split file, metrics) so any number in the thesis can be reproduced.
- Report negative and disappointing results plainly. Do not tune on the test set. Do not call the system "clinical-grade", "diagnostic" or "validated".
- It is a decision-support and triage research prototype. A clinician always makes the decision.
- No patient-identifiable data in the repo, logs, prompts or screenshots. Strip DICOM tags.
- Ask before large downloads, paid services or anything that touches data access agreements.
- Keep commits small. One experiment per branch. Write a short `docs/decisions/NNN-title.md` for every design decision (what, why, alternatives rejected).
- Compute budget: Colab free T4 plus a local machine. Prefer approaches that fit this; note when something needs more.
- Known critical gotcha: `ImageFolder` sorts classes alphabetically (`benign=0, malignant=1, normal=2`). `CLASS_NAMES` must match in training and `server.py`. Re-verify after any retraining.
- Known quirk: the dataset has a folder typo "Bengin cases" handled in `prepare_data.py`.
- The repo may sit in OneDrive, which has caused `.venv` file-locking. Recommend moving `.venv` and data outside OneDrive.

---

## 2. Project state (verified against repo commit cc74a06; see LungCare_Repo_Audit.md)

- Repo: github.com/AcmeDev0/LungCare. Pipeline: Kaggle JPGs -> duplicate removal (29 pairs) -> stratified image-level 70/15/15 split (737/158/159 of 1,054) -> `train_ct_v2.py` (EfficientNet-B4, weighted sampler, early stopping on val macro-F1) -> temperature scaling (T = 0.64) -> ONNX -> FastAPI (`/predict`, `/predict/dicom`, `/explain` Grad-CAM) -> React/Vite frontend.
- Current v2 test results (n = 159, image-level): macro AUC 0.951 (CI 0.914 to 0.980), malignant sensitivity 79/82 (CI 0.90 to 0.99), benign recall 10/16 (CI 0.39 to 0.82). The older v1 numbers (AUC 0.9628) came from a validation set with byte-identical training images; never cite them.
- Known open problems from the audit: no patient-level split (patient IDs absent), likely acquisition shortcuts (Grad-CAM on the patient table in benign and normal examples), weak benign class, DICOM windowing mismatch, no abstain or out-of-distribution handling, stale README, no tests.
- The repo covers CT only. There is no chest X-ray model; do not claim one.
- Document IDs follow a convention (LCD-PC-001, LCD-MER-001). Keep it.

---

## 3. Phase 0: audit checklist (produce `AUDIT.md`)

Rate each item PASS / RISK / FAIL with file and line evidence.

Data and leakage (highest priority)
- Is the train/val/test split done at patient level? IQ-OTH/NCCD is slice-based from a small number of patients (my recollection: roughly 110 patients and about 1,190 slices, with very few benign cases; verify against the dataset documentation). If slices from one patient appear in both train and test, the AUC is inflated. Check whether patient IDs even exist. If not, the current results can only be treated as development-stage.
- Class balance per patient, not per slice. Count unique patients per class.
- Duplicate or near-duplicate slices across splits (perceptual hash check).
- Single-centre, single-scanner dataset: note domain-shift risk.

Modelling and evaluation
- Preprocessing: HU windowing, resizing, normalisation, augmentation realism (no flips that break anatomy conventions without justification).
- Metrics: is AUC macro or one-vs-rest? Confidence intervals? Sensitivity at what specificity? Calibration (ECE, Brier)? Confusion matrix on benign class?
- Threshold selection: on validation only?
- Explainability: Grad-CAM present? Is it checked to be on lung and nodule, not on borders or text artefacts?
- Reproducibility: seeds, requirements pinned, split saved to disk.

Claims versus reality
- `config.py` defines an X-ray data path, but there is no X-ray data or model. Flag any claim of CXR capability that has no CXR training or test data.
- Model card and manual: list every claim that the evidence does not support.

Engineering
- `server.py`: input validation, DICOM parsing and anonymisation, error handling, class-order alignment, model versioning, logging without PHI, tests, Dockerfile, CPU inference latency.

Output: `AUDIT.md` with a prioritised fix list and an honest "what can we truthfully claim today" paragraph.

---

## 4. Data acquisition plan (verify access terms and counts before use)

CT, nodule-level, with labels and annotations
- LIDC-IDRI (TCIA): about 1,000 patients, nodule outlines and radiologist malignancy ratings (ratings are not pathology-proven; state this limitation).
- LUNA16: curated subset of LIDC for nodule detection benchmarks.
- NLST (via NCI data access request): screening trial with outcomes. Strongest for risk and incidence; requires an application, so start now.
- Medical Segmentation Decathlon Task06 (lung tumours), LUNG-PET-CT-Dx (TCIA, PET/CT).

Imaging linked to biology (for Section 6)
- NSCLC Radiogenomics (TCIA): CT plus PET plus gene expression and EGFR/KRAS status for a subset.
- TCGA-LUAD / TCGA-LUSC (GDC): RNA-seq, mutations, survival. CPTAC-LUAD: proteomics and metabolic pathway data. Some have matched TCIA imaging.

Chest X-ray (the realistic rural modality) and TB confounder
- NIH ChestX-ray14, CheXpert, VinDr-CXR, JSRT (nodules), TBX11K, Shenzhen and Montgomery TB sets.
- In many African settings TB, fungal infection and old scarring are the main nodule or mass mimics. Models trained only on Western screening data do not account for this. Treat "cancer versus TB versus normal" as a core research question, not an afterthought.

Local data (the original contribution)
- Public African lung imaging data is scarce. Plan a retrospective, de-identified collection from a Nigerian teaching hospital (for example UCH Ibadan radiology and pathology, subject to approval).
- Requirements: institutional ethics approval (UI/UCH or NHREC route), data-sharing agreement, compliance with the Nigeria Data Protection Act 2023, consent or documented waiver, de-identification protocol, pathology-confirmed labels where possible, scanner and site metadata recorded.
- Design the schema now (Appendix A) so local data can be added later without redoing the pipeline.
- Consider federated or "data stays at site" training for future multi-hospital work.

Pipeline requirements
- DICOM to NIfTI/NPY with HU preserved; resample to isotropic spacing; lung segmentation (use a pretrained model such as TotalSegmentator or lungmask, and verify output); nodule crops (2.5D or 3D patches).
- Patient-level splits stored as CSV files and versioned. A fixed external-validation set that is never used for tuning.
- Data card for every dataset (source, licence, size, known biases).

---

## 5. Model upgrade plan (nodule-level, calibrated, uncertain)

Baselines first (must be beaten honestly)
- Clinical risk models: Brock (PanCan) model, Lung-RADS category logic, volume doubling time where serial scans exist.
- Simple radiomics (PyRadiomics) plus logistic regression or gradient boosting.
- Your current 2D EfficientNet re-evaluated at patient level.

Candidate models
- 2.5D or 3D CNN on nodule patches (for example 3D ResNet or a small 3D EfficientNet). Compare with a pretrained medical foundation model as a frozen feature extractor plus a light head, which suits a Colab T4 and small data.
- Multi-task head: malignancy probability, nodule attributes (spiculation, lobulation, texture, calcification from LIDC annotations), and biological auxiliary targets (Section 6).
- Fusion with tabular clinical inputs (age, sex, smoking or biomass exposure, nodule size, location) for personalisation.

Trust properties (these make it "able to exist in a healthcare system")
- Calibration: temperature scaling or isotonic regression; report ECE, Brier, reliability plots.
- Uncertainty: deep ensembles or MC dropout; conformal prediction for coverage-guaranteed prediction sets; an explicit "abstain / refer to specialist" output.
- Out-of-distribution detection (different scanner, different anatomy, non-chest image) so it refuses bad inputs.
- Explainability checked quantitatively (does attribution overlap the nodule?), not just displayed.
- Fairness and robustness: performance by sex, age band, scanner, site, slice thickness; stress tests with noise, low dose, and photographed-film artefacts.

Evaluation protocol
- Patient-level cross-validation plus a locked external test set.
- Primary: AUROC and sensitivity at a clinically motivated fixed specificity, with bootstrap 95% CIs. Secondary: AUPRC, calibration, decision-curve analysis, subgroup analyses.
- Ablations: each component's contribution, shown in a table.
- Statistical comparison against baselines (DeLong for AUC).

---

## 6. Computational biology layer (cancer metabolism and pathology)

Principle: CT pixels do not directly measure metabolism. Be explicit about what is inferred versus measured, and treat every link as a hypothesis to test.

Ideas ranked by feasibility in weeks
1. Pathway-score auxiliary heads (feasible): using NSCLC Radiogenomics and matched TCGA/TCIA cases, compute per-patient pathway scores (MSigDB Hallmark: glycolysis, hypoxia, oxidative phosphorylation, MYC targets, EMT; key genes such as SLC2A1/GLUT1, HK2, LDHA, PKM). Train the imaging model to predict them as auxiliary targets and test whether doing so improves malignancy prediction and interpretability. Report n carefully; the matched sample is small, so use cross-validation and expect wide CIs.
2. PET link to the Warburg effect (feasible with LUNG-PET-CT-Dx): relate SUVmax (FDG uptake, a clinical proxy for glycolysis) to CT-derived features; use as a teacher signal for CT-only inference.
3. Histology and subtype awareness: adenocarcinoma, squamous cell and small-cell differ in biology and imaging. Predict subtype where labels exist; this is relevant to Africa given reports of never-smoker adenocarcinoma and household air-pollution exposure (verify the epidemiology from primary sources before asserting it).
4. Growth dynamics (aligns with your PINN work): use volume doubling time from serial scans; later, a physics-informed reaction-diffusion tumour growth model with oxygen/glucose fields (Fisher-Kolmogorov type) as a regulariser or as a mechanistic feature. Treat this as Phase 2 and a PhD bridge, not a three-week target.
5. Knowledge-graph or pathway priors from KEGG/Reactome to structure the latent space. Optional, only if time allows.

Deliverable for this section: a short, honest "what the model knows biologically" report: what is predicted, from which data, with what accuracy, and what is not claimed.

---

## 7. Clinical-validation readiness (what is achievable)

Be clear in all writing: in three weeks the goal is pre-clinical and validation-ready, not clinically validated.

Staged pathway
1. Retrospective internal then external validation (public datasets, then local hospital data).
2. Silent prospective ("shadow mode") evaluation at a partner site: model runs, clinicians never see it.
3. Reader study: radiologists with and without the tool.
4. Prospective impact study, then regulatory submission as software as a medical device (confirm the current NAFDAC requirements for software devices; do not assume).

Reporting and quality standards to follow from day one
- TRIPOD+AI (prediction model reporting), CLAIM (imaging AI), PROBAST+AI (risk of bias), STARD-AI (diagnostic accuracy), DECIDE-AI (early live evaluation), plus a model card and data card.
- For startup or lab productisation later: ISO 14971 (risk management), IEC 62304 (software lifecycle), ISO 13485 (quality management); keep a risk register and traceability from requirement to test.

Intended-use statement (write it first): who uses it, on what input, for what decision, with what failure handling.

---

## 8. Ethics and Africa / rural design

- Follow WHO guidance on ethics and governance of AI for health; document consent, privacy, accountability and bias handling.
- Data sovereignty: keep data in-country where possible; document who owns models trained on local data; no raw-data export without approval.
- Bias audit: acknowledge that public datasets under-represent African populations, scanners and disease patterns, and measure it.
- Deployment for low-resource settings: CPU-only inference, ONNX export and INT8 quantisation, small model via distillation, offline-first operation, low-bandwidth teleradiology workflow, simple referral report in plain language, support for CXR first and CT at referral centres.
- Triage framing: the tool prioritises who gets referred, it does not diagnose. Define failure behaviour (abstain, refer) for poor image quality.
- Human-in-the-loop and an audit log for every prediction (no PHI).
- Community and clinician engagement: involve at least one radiologist and one oncologist or pulmonologist as advisers; record their feedback.

---

## 9. Thesis, grant and publication scaffolding

Working thesis title (adjust with supervisor)
"Calibrated, biologically informed lung cancer risk estimation from thoracic imaging for low-resource clinical settings"

Three aims (each maps to one publication, matching the goal of three papers by Nov 2027)
1. Leakage-free benchmark and calibrated uncertainty for lung nodule malignancy: show how much published-style slice-level performance drops under patient-level evaluation, and fix it.
2. Radiogenomic and metabolic auxiliary learning: does pathway-aware training improve accuracy, calibration or interpretability?
3. TB versus cancer versus normal triage under domain shift (CXR and CT) for African settings, with a local pilot dataset.

Grant framing
- Problem: late-stage lung cancer presentation, scarce radiologists, TB confounding, no locally validated tools.
- Novelty: patient-level validated, biologically grounded, uncertainty-aware, designed for low-resource deployment, with a local data pipeline.
- Funding routes to check for current calls (verify eligibility and deadlines): institutional and TETFund routes, AI-for-development and global-health data funds (for example IDRC AI4D, Lacuna Fund, Wellcome, Gates, NIH Fogarty), plus Canadian options for the PhD stage (for example IDRC, CIHR, Mitacs).
- Outputs the agent should draft: 1-page concept note, 5-page proposal skeleton, budget template, ethics application draft, data management plan.

---

## 10. Three-week execution plan (adjust after the audit)

Week 1: Audit and honest baseline
- Day 1-2: `AUDIT.md`; fix env (move `.venv` out of OneDrive); lock splits.
- Day 3-4: patient-level re-evaluation of the current model; add calibration and CIs.
- Day 5-7: data pipeline for LIDC-IDRI/LUNA16 (DICOM to volumes, lung segmentation, nodule crops); start NLST and TCIA access requests; draft ethics and data-governance outline; draft intended-use statement.

Week 2: Better model
- 2.5D/3D nodule model and radiomics plus Brock baselines; multi-task attributes; ensembles and conformal prediction; external test on a held-out dataset; first ablation table.

Week 3: Biology, trust and packaging
- Pathway auxiliary heads on NSCLC Radiogenomics/TCGA; attribution-overlap checks; subgroup and OOD analyses; update FastAPI (calibrated probability, uncertainty, abstain, model version, no PHI); model card, data card, TRIPOD+AI checklist; thesis chapter outline and grant concept note.

Definition of done at week 3
- Honest patient-level numbers with CIs and calibration; at least one external test; documented baselines; biology section with limitations; reproducible repo; ethics and validation roadmap; draft concept note.

---

## 11. Repo structure to create

```
LungCare/
  AGENTS.md            (this file)
  AUDIT.md
  docs/decisions/      (design decision records)
  docs/cards/          (model card, data cards, intended use)
  docs/compliance/     (TRIPOD+AI, CLAIM checklists, risk register)
  data/                (outside OneDrive if possible; never commit)
  splits/              (patient-level CSVs, versioned)
  src/{data,models,train,eval,uncertainty,biology,serve}/
  experiments/         (configs and logs)
  tests/
  notebooks/
```

---

## 12. MCP servers and resources to connect (verify availability and permissions)

- Hugging Face MCP (already connected for you): find medical imaging models, datasets and spaces, host model and data cards, run jobs.
- GitHub MCP or the Claude GitHub integration: version control, issues per aim, pull-request reviews.
- Filesystem MCP (scoped to the LungCare folder only): lets an agent read the project without access to the rest of your drive.
- Documentation lookup (for example Context7-style servers): current PyTorch, MONAI, FastAPI, pydicom docs.
- Literature: PubMed and arXiv MCP servers (community-built, check maintenance and trust), plus a Zotero connection to keep references in one library.
- Experiment tracking: Weights & Biases or MLflow, whichever has a maintained MCP server for you.
- Notebook execution: a Jupyter MCP server for running experiments (or keep training in Colab and sync weights, as already works for you).
- Useful non-MCP libraries to pin: MONAI, pydicom, SimpleITK, PyRadiomics, TotalSegmentator or lungmask, scikit-learn, MAPIE (conformal), netcal or similar (calibration), ONNX Runtime.
- Public data portals (access by download or request, not MCP): TCIA, NCI Cancer Data Access System (NLST), GDC, MSigDB, PhysioNet.
- Security rule for any MCP: least privilege, no PHI, review tool permissions, never give an agent credentials to patient data systems.

---

## Appendix A: minimal local-data schema (de-identified)

patient_pseudo_id, site, scanner_model, kVp, slice_thickness, acquisition_date_offset, age_band, sex, smoking_or_biomass_exposure, TB_history, imaging_modality, nodule_id, nodule_size_mm, nodule_location, pathology_label (adenocarcinoma / squamous / small-cell / benign type / TB / other), pathology_confirmed (yes/no), follow_up_months, outcome, consent_status.

## Appendix B: first-response checklist for the agent

When you start a session: read this file, run the audit commands read-only, list what you could not verify, and ask Famo the open questions in Section 13.

## 13. Open questions for Famo

1. Primary modality for the thesis: CT-first (cleaner data) or CXR-first (more realistic for rural Africa), with the other as secondary?
2. Who is your supervisor, and do they have hospital or data access (for example UCH Ibadan radiology and pathology)?
3. Compute available beyond Colab T4?
4. Do you want the thesis centred on the leakage-free benchmark (safer) or the biology layer (more novel, riskier)?

## Research-track scope and instruction precedence

Sections 1–13 above describe the existing IQ-OTH/NCCD 2D research workflow and apply when changing that legacy track. The separate LUNA16 3D candidate-classification track is governed by `.github/copilot-instructions.md` and the documents under `research/`. Keep the 2D files and paths in place; do not extend its model, data pipeline, API, checkpoints, or metrics to represent the LUNA16 work. This clarification scopes the instructions without replacing the legacy research brief.
