# LungCare repo audit

Repo: github.com/AcmeDev0/LungCare, commit cc74a06 (2026-08-26, "explainanibily frontend modified").
Date of audit: 2026-12-09.

## What I could and could not check

Read in full: `README.md`, `config.py`, `scripts/training/train_ct_v2.py`, `scripts/training/balanced_loader.py`, `scripts/dataset/create_final_split.py`, `api/server.py`.
Read in part: `api/gradcam.py`, `frontend/src/App.jsx` (API calls only), `requirements.txt`, `.gitignore`.
Read: all JSON and CSV reports under `models/`, and three Grad-CAM images (Benign case 7, Malignant case 86, Normal case 28).
Not read: `scripts/evaluate.py`, `scripts/train.py` (v1), `scripts/calibration/calibrate_ct_v2.py`, `api/server_onnx.py`, ONNX export/verify scripts, `prepare_data.py`, the frontend UI code, and the two .docx documents.
Not possible: re-running anything. Images and checkpoints are git-ignored, so the repo alone cannot reproduce the results.

## 1. What is implemented (the core engine and workflow)

```
Kaggle IQ-OTH/NCCD JPG images (benign / malignant / normal)
  -> prepare_data.py, verify_dataset.py, clean_dataset.py
  -> remove_duplicates_ct.py        29 byte-identical duplicate pairs removed
  -> create_final_split.py          SHA-256 duplicate check, stratified random 70/15/15, seed 42
                                    1,054 images: train 737 / val 158 / test 159
  -> train_ct_v2.py                 EfficientNet-B4 (ImageNet), head 1792->512->3 with BatchNorm and dropout,
                                    5 epochs frozen then unfrozen at lr 1e-5, AdamW, AMP,
                                    WeightedRandomSampler (inverse class frequency), plain cross-entropy,
                                    early stopping on validation macro-F1 (stopped at epoch 41),
                                    test set evaluated once at the end
  -> calibrate_ct_v2.py             temperature scaling fitted on validation, T = 0.64
  -> export to ONNX + verify scripts
  -> FastAPI                        /predict, /predict/dicom, /explain (Grad-CAM), /health, /model/info
  -> React + Vite frontend          calls health, model info, predict, explain
```

Preprocessing at train and inference: resize shorter side to 256, centre crop 224, ImageNet normalisation. Training augmentation: random crop, horizontal flip, rotation 10 degrees, small affine, small brightness/contrast jitter.

Good engineering that is already in place:
- Class-order guards in `config.py`, `train_ct_v2.py`, the checkpoint metadata and `server.py` (the old alphabetical-index bug is fixed and enforced).
- Exact-duplicate removal and a leakage report (14 byte-identical train/val pairs were found in the first split).
- Test set touched once; temperature scaling; Grad-CAM endpoint; clear disclaimers; the split summary honestly records `patient_level_split: false`.

## 2. Current results (v2 model, test set, n = 159, image-level split)

| Metric | Value | 95% CI (my calculation) |
|---|---|---|
| Accuracy | 0.868 | n/a |
| Balanced accuracy | 0.797 | n/a |
| Macro F1 | 0.775 | n/a |
| Macro one-vs-rest AUC | 0.951 | 0.914 to 0.980 (bootstrap on per-image probabilities) |
| Malignant sensitivity | 79/82 = 0.963 | 0.898 to 0.987 (Wilson) |
| Malignant specificity | 77/77 = 1.000 | 0.952 to 1.000 (Wilson) |
| Malignant-vs-rest AUC | 0.997 | 0.992 to 1.000 (bootstrap) |
| Benign recall | 10/16 = 0.625 | 0.386 to 0.815 (Wilson) |
| Benign-vs-normal AUC | 0.799 | 0.66 to 0.93 (bootstrap) |
| Normal recall | 49/61 = 0.803 | 0.687 to 0.884 (Wilson) |

Confusion matrix (rows actual, columns predicted; order benign, malignant, normal):
```
benign    10   0   6
malignant  1  79   2
normal    12   0  49
```
Calibration: ECE 0.059 to 0.044 on test after temperature scaling (Brier 0.201 to 0.191). With n = 159 that change is within noise.

Do not quote the older headline numbers (AUC 0.9628, 97% malignant sensitivity). They belong to the v1 model on a validation set that shared 14 byte-identical images with training.

## 3. Findings, ranked

### P0: results are likely optimistic, and the project cannot yet claim generalisation

1. **Image-level split with neighbouring slices.** The split is a random stratified split of images. Evidence that neighbouring slices of the same scan are spread across splits:
   - Duplicate pairs and train/val leakage pairs sit at adjacent file numbers (for example benign 104/105, 15/16; train 10 vs val 9), so file numbering appears to follow scan order.
   - For every class, 75% to 93% of test images have a same-class training image at file-number distance 1, and 95% to 100% within distance 2.
   - Caution: a random split also produces high adjacency, so this alone does not prove same-patient leakage. It shows that nothing in the split prevents it, and the duplicate evidence suggests it is happening.
   - From my recollection of the dataset documentation (verify it): about 110 patients (40 malignant, 15 benign, 55 normal). That implies roughly 14 slices per malignant patient and about 8 per benign patient, so the 16 benign test images may come from only about 2 patients.
2. **Grad-CAM suggests acquisition shortcuts.** In the three images I opened, the benign and normal predictions are driven by the patient table and image corners, with weak or no emphasis on the lungs. The malignant example highlights the chest region. This is a small qualitative sample and Grad-CAM from the last feature layer is coarse, but it matches the README's own suspicion. Together with perfect malignant specificity (77/77) it is the pattern you would expect if malignant scans differ systematically in acquisition from the other two classes.
   - Also check class versus image size: 59 of 1,083 images are 801x512 or 623x512, and I could not see which class they belong to.

### P1: weak points in the model and the API

3. **Benign class is not reliable.** Recall 0.625 (CI 0.39 to 0.82), benign-vs-normal AUC 0.80, and 12 of 61 normal images are called benign. Model selection used validation macro-F1 with only 15 benign validation images, so checkpoint choice is noisy.
4. **Decision rule and safety wording.** The server always returns argmax and labels a "normal" prediction `ROUTINE_REVIEW`. Two of the three missed malignant cases were called normal with malignant probability 0.05 to 0.08, so a threshold rule would not catch them. There is no abstain option and no out-of-distribution check, so a non-CT image still gets a prediction.
5. **DICOM path does not match training.** `load_dicom_as_pil` ignores the window tags in the file and always applies centre -600 / width 1500 (the README says the file's window is used when present). The training images are JPEGs of unknown windowing, so DICOM inputs may be shifted. MONOCHROME1 images, multi-frame files and `.dcm` detection by file name are not handled. There is no de-identification.
6. **API hardening.** CORS allows all origins with credentials enabled, there is no authentication and no audit log, inference runs synchronously inside async endpoints, `/model/info` reloads the checkpoint on every call, and `torch.load(weights_only=False)` is used (acceptable for your own checkpoints, not for any uploaded or downloaded ones).

### P2: reproducibility and hygiene

7. The repo cannot reproduce its own numbers: data and weights are git-ignored, there is no pinned lock file, no `tests/` folder (the README lists one), the v2 seed function does not set deterministic cuDNN flags, and metrics files do not record the git hash or config.
8. The README is stale: it still describes the old class-name mismatch (fixed in `config.py`), old split counts (878/219), and v1 metrics. Both v1 (`train.py`, `evaluate.py`) and v2 pipelines coexist. `config.py` defines an X-ray path with no X-ray data or model.
9. Reports contain absolute Windows and Colab paths.

## 4. What this means for the thesis

- The IQ-OTH/NCCD dataset (about 110 patients, no patient IDs, probably single centre) can support a methods study, not a clinical-style claim.
- Your best asset is the story you have already started: the repo documents duplicate removal, leakage and an honest split note. Quantifying how much performance drops once the split respects patients, and showing the shortcut evidence, is a legitimate first paper and the core of aim 1 in the brief.
- The new modelling work (nodule-level, calibrated, biology-informed, TB-aware) needs other data: LIDC-IDRI/LUNA16, NLST, NSCLC Radiogenomics, and later local hospital data. See `LungCare_Agent_Brief.md`.

## 5. First actions, in order (about 3 to 4 days)

1. Download the dataset from Kaggle again and build pseudo-patient groups: contiguous file-number blocks within each class, merged with image-embedding similarity and image-size metadata. Save as `splits/groups.csv`.
2. Re-evaluate v2 with GroupKFold (patient-level proxy), 5 folds or more, with CIs. Report the drop in macro AUC, benign recall and malignant sensitivity.
3. Shortcut probes: (a) lung-segmented and lung-masked input; (b) background-only input (lungs masked out) and see whether the class is still predictable above chance; (c) per-class image size, brightness and table position statistics.
4. Quantify Grad-CAM quality: fraction of attribution mass inside a lung mask, per class, over the whole test set rather than a few examples.
5. Fix the API: DICOM windowing and MONOCHROME1, de-identification, restricted CORS, an abstain output, input validation (reject non-chest images), and rename the normal flag so it does not imply safety.
6. Refresh the README, add tests (class order, preprocessing parity between train and server, DICOM conversion), pin dependencies, record git hash and config in every metrics file.
