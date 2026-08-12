# LungCare --- AI-Assisted Lung CT Classification

LungCare is an experimental AI-assisted medical imaging project for
classifying lung CT images into three categories:

-   **Benign**
-   **Malignant**
-   **Normal**

The current system uses a deep learning image classifier based on
**EfficientNet-B4**, with a FastAPI inference service for local
deployment.

> **Clinical disclaimer:** LungCare is a research and decision-support
> prototype. It is **not a medical device and must not be used as a
> standalone diagnostic system**. Model predictions require review by an
> appropriately qualified radiologist or clinician. The current model
> has not been clinically validated, prospectively tested, or
> cleared/approved for clinical use.

------------------------------------------------------------------------

## Project Status

### Current status

  Component                         Status
  --------------------------------- --------------------
  CT dataset organized              Complete
  3-class CT model training         Complete
  PyTorch model (`.pth`)            Available
  ONNX model (`.onnx`)              Available
  Validation evaluation             Complete
  FastAPI server                    Working locally
  `/predict` endpoint               Working
  DICOM support                     Implemented in API
  Grad-CAM explainability           In progress
  Shortcut-learning investigation   In progress
  Frontend                          Not yet built
  Clinical validation               Not performed

The current development direction is intentionally staying with the
**three-class formulation**. The benign class will not be removed at
this stage.

------------------------------------------------------------------------

## 1. Problem Definition

The current LungCare model performs image-level classification:

``` text
CT image
   │
   ▼
EfficientNet-B4
   │
   ▼
┌──────────┬───────────┬──────────┐
│ Benign   │ Malignant │ Normal   │
└──────────┴───────────┴──────────┘
```

This should be understood as **three-class image classification**, not
as definitive patient-level lung cancer diagnosis.

A prediction of `normal` does not establish that a patient is healthy,
and a prediction of `benign` does not establish that a lesion is
definitively benign.

------------------------------------------------------------------------

## 2. Dataset

The CT dataset follows the standard `torchvision.datasets.ImageFolder`
structure:

``` text
data/
└── ct/
    ├── train/
    │   ├── benign/
    │   ├── malignant/
    │   └── normal/
    │
    └── val/
        ├── benign/
        ├── malignant/
        └── normal/
```

The data-preparation pipeline supports flat, pre-split, and CSV-labelled
source datasets and records source-to-destination mappings in a manifest
CSV for data lineage. fileciteturn11file0L13-L21
fileciteturn11file7L829-L835

### Current CT distribution

Based on the current dataset:

  Class           Train   Validation       Total
  ----------- --------- ------------ -----------
  Benign             96           24         120
  Malignant         449          112         561
  Normal            333           83         416
  **Total**     **878**      **219**   **1,097**

The dataset is therefore strongly imbalanced toward malignant and normal
relative to benign.

### Important dataset limitation

The current preparation script supports random file-level splitting for
some dataset modes. The project should verify whether the source images
contain multiple slices/images from the same patient before treating the
validation results as independent patient-level performance. The current
preparation script documents a file-level shuffle/split mechanism for
applicable modes. fileciteturn11file7L838-L839

For future research-grade evaluation, patient-level separation should be
established whenever patient identifiers are available.

------------------------------------------------------------------------

## 3. Model Architecture

The current model uses:

-   **Backbone:** EfficientNet-B4
-   **Input:** 224 × 224 RGB image
-   **Pretraining:** ImageNet
-   **Classifier:** custom multilayer head
-   **Output:** three logits/classes
-   **Dropout:** 0.4

The training pipeline defines EfficientNet-B4 as the backbone and 224 ×
224 as the input resolution. fileciteturn12file2L262-L270

The classifier head consists of:

``` text
EfficientNet-B4
      │
      ▼
Dropout(0.4)
      │
Linear → 512
      │
BatchNorm
      │
ReLU
      │
Dropout(0.2)
      │
Linear → 3
```

The API uses the same classifier structure for inference.
fileciteturn13file2L186-L203

------------------------------------------------------------------------

## 4. Class Mapping

The actual `ImageFolder` class mapping for the current dataset is:

``` python
{
    "benign": 0,
    "malignant": 1,
    "normal": 2
}
```

This mapping is important because `ImageFolder` assigns class indices
alphabetically.

The API explicitly uses:

``` python
CLASS_NAMES = ["benign", "malignant", "normal"]
```

to match this mapping. fileciteturn13file2L212-L216

### Important implementation note

The training configuration currently contains:

``` python
CLASS_NAMES = ["normal", "benign", "malignant"]
```

while the actual `ImageFolder` indices are:

``` text
0 = benign
1 = malignant
2 = normal
```

This configuration should be corrected before any future retraining so
that class names, loss weights, reports, confusion matrices, and stored
metadata all use the same ordering.

The current training code also defines class weights as
`[1.0, 1.5, 3.0]`. Because of the actual `ImageFolder` ordering, these
weights do not correspond to the comment claiming that the malignant
class receives the highest weight. fileciteturn13file0L17-L31

**Do not retrain the current model until this mapping is explicitly
reconciled.**

------------------------------------------------------------------------

## 5. Training Strategy

The training pipeline uses:

-   AdamW optimizer
-   Cosine annealing learning-rate scheduler
-   50 maximum epochs
-   batch size 32
-   learning rate `1e-4`
-   weight decay `1e-4`
-   early stopping patience of 10
-   five-epoch backbone warm-up
-   EfficientNet-B4 fine-tuning

The backbone is initially frozen and then unfrozen after the warm-up
period with a lower learning rate. fileciteturn12file0L18-L31

The best checkpoint is selected using validation ROC-AUC rather than
accuracy alone. fileciteturn12file0L61-L81

------------------------------------------------------------------------

## 6. Current Model Evaluation

The current CT validation set contains:

``` text
219 samples
```

Reported performance:

  Metric                      Result
  ------------------------- --------
  Accuracy                    0.8858
  Macro F1                    0.7481
  Weighted F1                 0.8722
  ROC-AUC                     0.9628
  Macro Average Precision     0.8442

### Per-class performance

  Class         Precision   Recall       F1
  ----------- ----------- -------- --------
  Benign           0.6364   0.2917   0.4000
  Malignant        0.9820   0.9732   0.9776
  Normal           0.8041   0.9398   0.8667

### Confusion matrix

Rows represent actual classes and columns represent predictions:

``` text
                 Predicted
              B     M     N

Actual B      7     1    16
Actual M      0   109     3
Actual N      4     1    78
```

The dominant error is:

``` text
Benign → Normal
```

with 16 validation examples.

This is the primary classification weakness currently being
investigated.

------------------------------------------------------------------------

## 7. API

LungCare exposes a FastAPI inference service.

Start the server with:

``` bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

The API documentation is available at:

``` text
http://127.0.0.1:8000/docs
```

### Available endpoints

``` text
GET  /health
POST /predict
GET  /model/info
POST /predict/dicom
```

The API accepts PNG, JPEG, TIFF and DICOM inputs according to the
current server implementation. fileciteturn13file1L100-L112

### Prediction endpoint

Example:

``` bash
curl -X POST \
  "http://127.0.0.1:8000/predict?modality=ct" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.jpg;type=image/jpeg"
```

Example response:

``` json
{
  "prediction": "malignant",
  "confidence": 0.9697,
  "probabilities": {
    "benign": 0.0019,
    "malignant": 0.9697,
    "normal": 0.0284
  },
  "risk_level": "HIGH",
  "recommendation": "HIGH suspicion for malignancy...",
  "disclaimer": "This result is AI-generated and must be reviewed by a qualified radiologist or pulmonologist before any clinical decision is made.",
  "modality": "ct",
  "inference_time_ms": 171.51
}
```

The current API performs the same 224 × 224 resize and ImageNet
normalization used for inference. fileciteturn13file2L237-L249

------------------------------------------------------------------------

## 8. DICOM Support

The API includes DICOM handling through `pydicom`.

The current implementation:

1.  Reads the DICOM pixel array.
2.  Converts the array to floating point.
3.  Applies the DICOM window center and window width when available.
4.  Clips the image to the selected window.
5.  Converts the result to an 8-bit image.
6.  Converts it to RGB for the classifier.

The current default CT window is approximately:

``` text
Window center = -600
Window width  = 1500
```

when these values are not supplied by the DICOM metadata.
fileciteturn13file2L252-L266

DICOM preprocessing should be validated carefully before any clinical
deployment.

------------------------------------------------------------------------

## 9. Model Explainability --- Grad-CAM

Grad-CAM is being added to LungCare to investigate **where the CNN is
focusing when making a prediction**.

The intended pipeline is:

``` text
CT image
   │
   ▼
EfficientNet-B4
   │
   ▼
Prediction
   │
   ▼
Grad-CAM
   │
   ▼
Activation heatmap
```

The first investigation focuses on:

-   benign cases misclassified as normal
-   correctly classified malignant cases
-   correctly classified normal cases

### Current observation

Preliminary inspection suggests that at least one benign Grad-CAM
example has strong activation near the image periphery/background rather
than clearly within the pulmonary region.

A malignant example appears to show substantially more activation within
the pulmonary/central region.

This is **evidence worth investigating, not proof of shortcut
learning**.

The working hypothesis is:

> The model may be using some acquisition, positioning, border, or
> background cues in addition to pulmonary features.

This will be tested systematically across multiple examples before
changing the training pipeline.

------------------------------------------------------------------------

## 10. Explainability Goals

The Grad-CAM investigation will evaluate whether the model's important
activation is generally associated with:

### Desired

``` text
Lung parenchyma
Pulmonary nodules
Relevant anatomical structures
```

### Suspicious

``` text
Image borders
Scanner/table/background
Text or labels
Non-pulmonary regions
Acquisition-specific artifacts
```

Grad-CAM is an interpretability/debugging method. It does not prove that
the highlighted region is the true pathological lesion and should not be
treated as a clinical localization tool without further validation.

------------------------------------------------------------------------

## 11. Why the Three-Class Formulation Is Being Retained

The current project will continue to classify:

``` text
Benign
Malignant
Normal
```

The benign class will **not** be removed at this stage.

This is intentional.

Benign findings represent clinically meaningful non-malignant
abnormalities and provide an important test of whether the model can
distinguish benign disease/findings from both malignancy and normal
anatomy.

The current benign-vs-normal weakness therefore becomes a useful
research problem rather than a reason to discard the class.

A future binary experiment may still be conducted as a separate research
baseline:

``` text
Malignant vs Non-malignant
```

but it will not replace the current three-class model unless
experimental evidence supports that decision.

------------------------------------------------------------------------

## 12. Clinical Interpretation

LungCare should be positioned as an **AI-assisted
screening/decision-support prototype**.

The three predictions should not be interpreted as definitive diagnoses.

### Normal

Means:

> The model's learned image representation most strongly matches the
> normal class.

It does **not** mean that the patient has no disease.

### Benign

Means:

> The model's learned image representation most strongly matches the
> benign class.

It does **not** establish that a nodule is pathologically benign.

### Malignant

Means:

> The model's learned image representation most strongly matches the
> malignant class.

It does **not** establish a cancer diagnosis.

Clinical decisions require appropriate radiological assessment and,
where indicated, further diagnostic investigation.

------------------------------------------------------------------------

## 13. Project Structure

Current project structure:

``` text
LungCare/
│
├── api/
│   └── server.py
│
├── data/
│   └── ct/
│       ├── train/
│       │   ├── benign/
│       │   ├── malignant/
│       │   └── normal/
│       └── val/
│           ├── benign/
│           ├── malignant/
│           └── normal/
│
├── docs/
│
├── models/
│   ├── checkpoints/
│   │
│   ├── export/
│   │   ├── lung_cancer_ct.onnx
│   │   └── lung_cancer_ct.pth
│   │
│   └── metrics/
│       ├── confusion_matrix_ct.png
│       ├── metrics_ct.json
│       └── ...
│
├── raw_data/
│
├── scripts/
│   ├── prepare_data.py
│   └── train.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

------------------------------------------------------------------------

## 14. Installation

Create and activate the Conda environment:

``` bash
conda create -n lungcare python=3.11
conda activate lungcare
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Important packages include:

``` text
torch
torchvision
fastapi
uvicorn
python-multipart
numpy
Pillow
pydicom
scikit-learn
matplotlib
seaborn
onnx
onnxruntime
pydantic
grad-cam
```

Verify the environment:

``` bash
python --version
python -c "import torch; print(torch.__version__)"
python -c "import torchvision; print(torchvision.__version__)"
python -c "import onnxruntime; print(onnxruntime.__version__)"
python -c "import fastapi; print(fastapi.__version__)"
```

------------------------------------------------------------------------

## 15. Running the API

From the project root:

``` bash
conda activate lungcare
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

Open:

``` text
http://127.0.0.1:8000/docs
```

Do not open `http://0.0.0.0:8000` in the browser. `0.0.0.0` is a server
bind address. Use `127.0.0.1:8000` for local browser access.

------------------------------------------------------------------------

## 16. Grad-CAM Development

Install:

``` bash
pip install grad-cam
```

Run on one image:

``` bash
python scripts/gradcam_ct.py \
  --image "data/ct/val/benign/Bengin case (7).jpg" \
  --target predicted
```

Generate a CAM for a specific class:

``` bash
python scripts/gradcam_ct.py \
  --image "data/ct/val/benign/Bengin case (7).jpg" \
  --target benign
```

Process a complete validation class:

``` bash
python scripts/gradcam_ct.py \
  --folder "data/ct/val/benign" \
  --target predicted
```

Outputs should be stored under:

``` text
models/metrics/gradcam/
```

------------------------------------------------------------------------

## 17. Model Artifacts

### PyTorch

``` text
models/export/lung_cancer_ct.pth
```

Used for PyTorch inference and Grad-CAM.

### ONNX

``` text
models/export/lung_cancer_ct.onnx
```

The training pipeline exports the model to ONNX with an input named
`image` and output named `logits`. fileciteturn12file1L201-L230

ONNX is intended for lightweight/cross-platform inference, while the
PyTorch model remains useful for explainability workflows.

------------------------------------------------------------------------

## 18. Development Roadmap

### Phase 1 --- Existing model

-   [x] Dataset organization
-   [x] EfficientNet-B4 training
-   [x] PyTorch checkpoint
-   [x] ONNX export
-   [x] Initial validation
-   [x] FastAPI inference

### Phase 2 --- Model audit

-   [x] Class distribution analysis
-   [x] Confusion matrix analysis
-   [x] Per-class metrics
-   [x] Manual prediction testing
-   [ ] Grad-CAM validation
-   [ ] Multi-image attention analysis
-   [ ] Shortcut-learning investigation
-   [ ] Data leakage/patient-level split audit
-   [ ] Dataset quality audit

### Phase 3 --- Model improvement

Only after Phase 2:

-   [ ] Correct and verify class-index configuration
-   [ ] Review preprocessing
-   [ ] Review augmentation
-   [ ] Investigate benign/normal confusion
-   [ ] Evaluate alternative sampling/loss strategies
-   [ ] Calibrate probabilities
-   [ ] Retrain only when justified
-   [ ] Compare against the current baseline

### Phase 4 --- Product

-   [ ] Web frontend
-   [ ] CT image viewer
-   [ ] Prediction dashboard
-   [ ] Probability visualization
-   [ ] Grad-CAM visualization
-   [ ] DICOM workflow
-   [ ] Structured report generation
-   [ ] Audit logging
-   [ ] Authentication and access control

### Phase 5 --- Research validation

-   [ ] Patient-level split
-   [ ] Independent test set
-   [ ] External validation dataset
-   [ ] Confidence intervals
-   [ ] Calibration analysis
-   [ ] Sensitivity/specificity analysis
-   [ ] Subgroup analysis where appropriate
-   [ ] Prospective validation if the project ever moves toward clinical
    research

------------------------------------------------------------------------

## 19. Current Research Questions

The project is currently investigating:

1.  Can an EfficientNet-B4 model classify lung CT images into benign,
    malignant, and normal categories?
2.  Why does the model perform substantially worse on benign cases?
3.  Does the model focus on pulmonary structures when making
    predictions?
4.  Is the model relying on image acquisition or background shortcuts?
5.  Can preprocessing and training improvements reduce benign-to-normal
    confusion?
6.  Can the model's probability outputs be appropriately calibrated?
7.  How does a three-class formulation compare with a separate
    malignant-vs-non-malignant baseline?

------------------------------------------------------------------------

## 20. Important Limitations

The current model has several limitations:

-   Small dataset size relative to clinical imaging applications.
-   Strong class imbalance, especially for benign cases.
-   Current validation performance is not equivalent to clinical
    performance.
-   Patient-level independence has not yet been established.
-   External validation has not yet been performed.
-   The current input is an image-level representation rather than a
    complete 3D CT volume.
-   Grad-CAM analysis is still preliminary.
-   Possible shortcut learning is being investigated.
-   The current model should not be used to make autonomous clinical
    decisions.

------------------------------------------------------------------------

## 21. Guiding Principle

The goal of LungCare is not simply to produce a high accuracy number.

The goal is to build a system whose:

``` text
Data
  ↓
Preprocessing
  ↓
Model
  ↓
Prediction
  ↓
Explanation
  ↓
Evaluation
  ↓
Clinical interpretation
```

can be inspected, reproduced, tested, and improved.

**Accuracy is only one part of the project.**

The current priority is therefore:

> **Understand the model before improving the model.**
