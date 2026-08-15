"""
LungCare — Central Configuration

Purpose
-------
Single source of truth for:
- Class definitions
- Dataset paths
- Model configuration
- Training configuration
- Image preprocessing
- Clinical inference thresholds
- Output directories

IMPORTANT
---------
The class mapping is fixed and MUST NOT be changed:

    benign     -> 0
    malignant  -> 1
    normal     -> 2
"""

from pathlib import Path

import torch

# =============================================================================
# PROJECT ROOT
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent


# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

DATA_DIR = PROJECT_ROOT / "data"

CT_DATA_DIR = DATA_DIR / "ct"
XRAY_DATA_DIR = DATA_DIR / "xray"

SUPPORTED_MODALITIES = ("ct", "xray")


# =============================================================================
# CLASS CONFIGURATION
# =============================================================================

# DO NOT CHANGE THE ORDER.
#
# This corresponds to torchvision.datasets.ImageFolder:
#
# benign     -> 0
# malignant  -> 1
# normal     -> 2

CLASS_NAMES = (
    "benign",
    "malignant",
    "normal",
)

CLASS_TO_IDX = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}

IDX_TO_CLASS = {
    0: "benign",
    1: "malignant",
    2: "normal",
}

NUM_CLASSES = len(CLASS_NAMES)


# =============================================================================
# CLASS VALIDATION
# =============================================================================

EXPECTED_CLASS_TO_IDX = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}

if dict(CLASS_TO_IDX) != EXPECTED_CLASS_TO_IDX:
    raise RuntimeError(
        "CRITICAL: LungCare class mapping has been modified.\n"
        f"Expected: {EXPECTED_CLASS_TO_IDX}\n"
        f"Found:    {CLASS_TO_IDX}"
    )

if tuple(IDX_TO_CLASS[i] for i in range(NUM_CLASSES)) != CLASS_NAMES:
    raise RuntimeError(
        "CRITICAL: CLASS_NAMES and IDX_TO_CLASS are inconsistent."
    )


# =============================================================================
# IMAGE CONFIGURATION
# =============================================================================

IMAGE_SIZE = 224

IMAGE_CHANNELS = 3

IMAGENET_MEAN = (
    0.485,
    0.456,
    0.406,
)

IMAGENET_STD = (
    0.229,
    0.224,
    0.225,
)


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

BACKBONE = "efficientnet_b4"

PRETRAINED = True

DROPOUT_RATE = 0.4

FREEZE_BACKBONE_EPOCHS = 5


# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

BATCH_SIZE = 32

NUM_EPOCHS = 50

LEARNING_RATE = 1e-4

FINE_TUNE_LEARNING_RATE = 1e-5

WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 10

GRADIENT_CLIP_NORM = 1.0

SEED = 42


# =============================================================================
# DATA AUGMENTATION
# =============================================================================

TRAIN_RESIZE = IMAGE_SIZE + 20

RANDOM_CROP = True

HORIZONTAL_FLIP_PROBABILITY = 0.5

ROTATION_DEGREES = 15

TRANSLATION = (0.05, 0.05)

BRIGHTNESS_JITTER = 0.1

CONTRAST_JITTER = 0.1


# =============================================================================
# DATA LOADING
# =============================================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_WORKERS = 4 if torch.cuda.is_available() else 2

PIN_MEMORY = torch.cuda.is_available()

PERSISTENT_WORKERS = NUM_WORKERS > 0


# =============================================================================
# CLASS WEIGHTS
# =============================================================================

# These weights are intentionally explicit.
#
# IMPORTANT:
#   0 = benign
#   1 = malignant
#   2 = normal
#
# Malignant receives the highest penalty because missed malignant
# cases are clinically more consequential than ordinary classification errors.

CLASS_WEIGHTS = (
    1.0,   # benign
    1.5,   # malignant
    3.0,   # normal
)


# =============================================================================
# CLINICAL INFERENCE CONFIGURATION
# =============================================================================

# Default multiclass decision threshold remains argmax.
#
# The malignant threshold is used only where the inference pipeline
# explicitly implements malignant-risk screening logic.

MALIGNANT_THRESHOLD = 0.35


# =============================================================================
# MODEL OUTPUT CONFIGURATION
# =============================================================================

OUTPUT_ACTIVATION = "softmax"

TASK_TYPE = "multiclass"

MODEL_INPUT_SHAPE = (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    IMAGE_SIZE,
)


# =============================================================================
# PROJECT OUTPUT DIRECTORIES
# =============================================================================

MODELS_DIR = PROJECT_ROOT / "models"

CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

EXPORT_DIR = MODELS_DIR / "export"

METRICS_DIR = MODELS_DIR / "metrics"

EVALUATION_DIR = METRICS_DIR / "evaluation"

CONFUSION_MATRIX_DIR = METRICS_DIR / "confusion_matrix"

GRADCAM_DIR = METRICS_DIR / "gradcam"

SHORTCUT_ANALYSIS_DIR = METRICS_DIR / "shortcut_analysis"

DATASET_REPORT_DIR = METRICS_DIR / "dataset"


# =============================================================================
# FILE CONFIGURATION
# =============================================================================

TRAINING_LOG = PROJECT_ROOT / "training.log"

DATASET_MANIFEST = DATA_DIR / "dataset_manifest.csv"


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    """
    Configure random seeds for reproducible experiments.
    """

    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# DIRECTORY INITIALIZATION
# =============================================================================

def create_project_directories() -> None:
    """
    Create all directories required for training, evaluation,
    visualization, and model export.
    """

    directories = [
        CHECKPOINT_DIR,
        EXPORT_DIR,
        METRICS_DIR,
        EVALUATION_DIR,
        CONFUSION_MATRIX_DIR,
        GRADCAM_DIR,
        SHORTCUT_ANALYSIS_DIR,
        DATASET_REPORT_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# MODALITY HELPERS
# =============================================================================

def get_modality_dir(modality: str) -> Path:
    """
    Return the dataset directory for a modality.
    """

    modality = modality.lower().strip()

    if modality not in SUPPORTED_MODALITIES:
        raise ValueError(
            f"Unsupported modality: '{modality}'. "
            f"Expected one of: {SUPPORTED_MODALITIES}"
        )

    return DATA_DIR / modality


# =============================================================================
# CONFIGURATION SUMMARY
# =============================================================================

def print_config() -> None:
    """
    Print the active LungCare configuration.
    """

    print("=" * 70)
    print("LUNGCARE CONFIGURATION")
    print("=" * 70)

    print(f"Project root       : {PROJECT_ROOT}")
    print(f"Data directory     : {DATA_DIR}")

    print(f"\nClasses             : {CLASS_NAMES}")
    print(f"Class mapping      : {CLASS_TO_IDX}")
    print(f"Number of classes  : {NUM_CLASSES}")

    print(f"\nImage size         : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Backbone           : {BACKBONE}")
    print(f"Pretrained         : {PRETRAINED}")

    print(f"\nBatch size         : {BATCH_SIZE}")
    print(f"Epochs             : {NUM_EPOCHS}")
    print(f"Learning rate      : {LEARNING_RATE}")
    print(f"Fine-tune LR       : {FINE_TUNE_LEARNING_RATE}")

    print(f"\nDevice             : {DEVICE}")
    print(f"Workers            : {NUM_WORKERS}")

    print(f"\nMalignant threshold: {MALIGNANT_THRESHOLD}")

    print("=" * 70)


if __name__ == "__main__":
    print_config()