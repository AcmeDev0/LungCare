"""
LungCare — CT Model Evaluation
================================

Evaluates the EXISTING trained CT model on the validation set.

This script does NOT retrain the model.

It uses:
    data/ct/val/
    models/export/lung_cancer_ct.pth

Outputs:
    models/metrics/evaluation_ct.json
    models/metrics/confusion_matrix_ct_evaluated.png
    models/metrics/malignant_thresholds_ct.csv
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "ct" / "val"
MODEL_PATH = ROOT / "models" / "export" / "lung_cancer_ct.pth"
METRICS_DIR = ROOT / "models" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Configuration
# ============================================================

IMAGE_SIZE = 224
BATCH_SIZE = 32

# IMPORTANT:
# This is the actual ImageFolder alphabetical mapping.
CLASS_NAMES = [
    "benign",
    "malignant",
    "normal",
]

MALIGNANT_INDEX = CLASS_NAMES.index("malignant")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Import the EXACT model architecture used during training
# ============================================================

sys.path.insert(0, str(ROOT))

from scripts.train import LungCancerClassifier


# ============================================================
# Validation preprocessing
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# Load validation dataset
# ============================================================

dataset = datasets.ImageFolder(
    root=str(DATA_DIR),
    transform=transform,
)

print("\nDataset")
print("-------")
print(f"Path: {DATA_DIR}")
print(f"Samples: {len(dataset)}")
print(f"Classes: {dataset.classes}")
print(f"Class mapping: {dataset.class_to_idx}")


# Verify expected mapping
expected_mapping = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}

if dataset.class_to_idx != expected_mapping:
    raise RuntimeError(
        f"Unexpected class mapping.\n"
        f"Expected: {expected_mapping}\n"
        f"Found:    {dataset.class_to_idx}"
    )


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# Load model
# ============================================================

print("\nLoading model...")
print(f"Model: {MODEL_PATH}")
print(f"Device: {DEVICE}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = LungCancerClassifier(
    num_classes=3,
    dropout_rate=0.4,
).to(DEVICE)


state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
)

model.load_state_dict(state_dict)
model.eval()

print("Model loaded successfully.")


# ============================================================
# Inference
# ============================================================

all_labels = []
all_preds = []
all_probs = []

print("\nRunning validation inference...")

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(loader):

        images = images.to(DEVICE)

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predictions = torch.argmax(
            probabilities,
            dim=1,
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_preds.extend(
            predictions.cpu().numpy()
        )

        all_probs.extend(
            probabilities.cpu().numpy()
        )

        if (batch_idx + 1) % 10 == 0:
            print(
                f"Processed "
                f"{min((batch_idx + 1) * BATCH_SIZE, len(dataset))}"
                f"/{len(dataset)}"
            )


y_true = np.asarray(all_labels)
y_pred = np.asarray(all_preds)
y_prob = np.asarray(all_probs)


# ============================================================
# Basic metrics
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred,
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
)


# ============================================================
# Classification report
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0,
)


# ============================================================
# Confusion matrix
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2],
)


# ============================================================
# Multiclass ROC-AUC
# ============================================================

try:

    roc_auc = roc_auc_score(
        y_true,
        y_prob,
        multi_class="ovr",
        labels=[0, 1, 2],
    )

except ValueError:

    roc_auc = None


# ============================================================
# Multiclass Average Precision
# ============================================================

try:

    average_precision = average_precision_score(
        np.eye(3)[y_true],
        y_prob,
        average="macro",
    )

except ValueError:

    average_precision = None


# ============================================================
# Malignant one-vs-rest metrics
# ============================================================

malignant_true = (
    y_true == MALIGNANT_INDEX
)

malignant_prob = y_prob[
    :, MALIGNANT_INDEX
]

# Default argmax prediction
malignant_pred = (
    y_pred == MALIGNANT_INDEX
)

malignant_sensitivity = recall_score(
    malignant_true,
    malignant_pred,
    zero_division=0,
)

malignant_specificity = recall_score(
    ~malignant_true,
    ~malignant_pred,
    zero_division=0,
)

malignant_precision = precision_score(
    malignant_true,
    malignant_pred,
    zero_division=0,
)

malignant_f1 = f1_score(
    malignant_true,
    malignant_pred,
    zero_division=0,
)


# ============================================================
# Threshold analysis
# ============================================================

threshold_results = []

for threshold in np.arange(
    0.10,
    0.91,
    0.05,
):

    threshold_pred = (
        malignant_prob >= threshold
    )

    sensitivity = recall_score(
        malignant_true,
        threshold_pred,
        zero_division=0,
    )

    specificity = recall_score(
        ~malignant_true,
        ~threshold_pred,
        zero_division=0,
    )

    precision = precision_score(
        malignant_true,
        threshold_pred,
        zero_division=0,
    )

    f1 = f1_score(
        malignant_true,
        threshold_pred,
        zero_division=0,
    )

    youden_j = (
        sensitivity +
        specificity -
        1
    )

    threshold_results.append({
        "threshold": round(
            float(threshold),
            2,
        ),
        "sensitivity": round(
            float(sensitivity),
            4,
        ),
        "specificity": round(
            float(specificity),
            4,
        ),
        "precision": round(
            float(precision),
            4,
        ),
        "f1": round(
            float(f1),
            4,
        ),
        "youden_j": round(
            float(youden_j),
            4,
        ),
    })


threshold_df = pd.DataFrame(
    threshold_results
)

threshold_path = (
    METRICS_DIR /
    "malignant_thresholds_ct.csv"
)

threshold_df.to_csv(
    threshold_path,
    index=False,
)


# ============================================================
# Save confusion matrix image
# ============================================================

plt.figure(
    figsize=(7, 6)
)

plt.imshow(cm)

plt.title(
    "CT Validation Confusion Matrix"
)

plt.colorbar()

plt.xticks(
    range(3),
    CLASS_NAMES,
    rotation=30,
)

plt.yticks(
    range(3),
    CLASS_NAMES,
)

plt.xlabel(
    "Predicted label"
)

plt.ylabel(
    "True label"
)

for i in range(3):

    for j in range(3):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
        )

plt.tight_layout()

cm_path = (
    METRICS_DIR /
    "confusion_matrix_ct_evaluated.png"
)

plt.savefig(
    cm_path,
    dpi=150,
)

plt.close()


# ============================================================
# Save complete metrics
# ============================================================

results = {
    "model": "EfficientNet-B4",
    "modality": "ct",

    "device": str(DEVICE),

    "dataset": {
        "path": str(DATA_DIR),
        "samples": len(dataset),
        "class_mapping": dataset.class_to_idx,
        "class_counts": {
            class_name: int(
                np.sum(
                    y_true == index
                )
            )
            for index, class_name
            in enumerate(CLASS_NAMES)
        },
    },

    "overall": {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "roc_auc_ovr": (
            float(roc_auc)
            if roc_auc is not None
            else None
        ),
        "average_precision_macro": (
            float(average_precision)
            if average_precision is not None
            else None
        ),
    },

    "per_class": report,

    "malignant": {
        "sensitivity_recall": float(
            malignant_sensitivity
        ),
        "specificity": float(
            malignant_specificity
        ),
        "precision": float(
            malignant_precision
        ),
        "f1": float(
            malignant_f1
        ),
    },

    "confusion_matrix": cm.tolist(),

    "threshold_analysis": threshold_results,
}


metrics_path = (
    METRICS_DIR /
    "evaluation_ct.json"
)

with open(
    metrics_path,
    "w",
) as f:

    json.dump(
        results,
        f,
        indent=2,
    )


# ============================================================
# Console report
# ============================================================

print("\n")
print("=" * 65)
print("LUNGCARE — CT VALIDATION RESULTS")
print("=" * 65)

print(
    f"\nSamples:       {len(dataset)}"
)

print(
    f"Accuracy:      {accuracy:.4f}"
)

print(
    f"Macro F1:      {macro_f1:.4f}"
)

print(
    f"Weighted F1:   {weighted_f1:.4f}"
)

if roc_auc is not None:

    print(
        f"ROC-AUC:       {roc_auc:.4f}"
    )

if average_precision is not None:

    print(
        f"Macro AP:      {average_precision:.4f}"
    )


print("\nPer-class performance")
print("-" * 65)

for class_name in CLASS_NAMES:

    metrics = report[class_name]

    print(
        f"{class_name:10s} "
        f"Precision={metrics['precision']:.4f}  "
        f"Recall={metrics['recall']:.4f}  "
        f"F1={metrics['f1-score']:.4f}"
    )


print("\nMalignant one-vs-rest")
print("-" * 65)

print(
    f"Sensitivity:   "
    f"{malignant_sensitivity:.4f}"
)

print(
    f"Specificity:   "
    f"{malignant_specificity:.4f}"
)

print(
    f"Precision:     "
    f"{malignant_precision:.4f}"
)

print(
    f"F1:            "
    f"{malignant_f1:.4f}"
)


print("\nConfusion matrix")
print("-" * 65)

print(
    "Rows = actual"
)

print(
    "Columns = predicted"
)

print(
    cm
)


print("\nSaved:")
print(
    f"Metrics:       {metrics_path}"
)

print(
    f"Confusion:     {cm_path}"
)

print(
    f"Thresholds:    {threshold_path}"
)

print("\nEvaluation complete.")