"""
=============================================================================
LungCare CT — Inference API
Selected model: EfficientNet-B4 CT V2
=============================================================================

Run:
    uvicorn api.server:app --host 127.0.0.1 --port 8000 --reload

Endpoints:
    GET  /health
    GET  /model/info
    POST /predict
    POST /explain
    POST /predict/dicom

Important:
    Research / decision-support prototype only.
    Model outputs are not independently clinically validated diagnoses.
=============================================================================
"""

import io
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from torchvision import models, transforms

from api.gradcam import (
    GradCAM,
    create_overlay,
    image_to_base64,
)


# -------------------------------------------------------------------------
# Optional DICOM support
# -------------------------------------------------------------------------

try:
    import pydicom

    DICOM_SUPPORTED = True
except ImportError:
    DICOM_SUPPORTED = False


# -------------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("lungcare.api")


# -------------------------------------------------------------------------
# Paths / model metadata
# -------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "lungcare_ct_v2_best.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "benign",
    "malignant",
    "normal",
]

CLASS_TO_IDX = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}

IMAGE_SIZE = 224
MAX_FILE_SIZE = 50 * 1024 * 1024


# -------------------------------------------------------------------------
# API
# -------------------------------------------------------------------------

app = FastAPI(
    title="LungCare CT API",
    description=(
        "Research-grade AI inference API for three-class lung CT "
        "image classification: benign, malignant, and normal. "
        "Outputs require qualified clinical review and must not be "
        "used as standalone diagnoses."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------------------------------
# Model architecture — EXACT match with V2 training
# -------------------------------------------------------------------------

def build_model() -> nn.Module:

    model = models.efficientnet_b4(
        weights=None
    )

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 3),
    )

    return model


# -------------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_model() -> nn.Module:

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"V2 checkpoint not found: {MODEL_PATH}"
        )

    logger.info(
        "Loading LungCare V2 checkpoint: %s",
        MODEL_PATH,
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    # V2 checkpoint structure
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        # Allows older/raw state_dicts if required
        state_dict = checkpoint

    # Validate stored metadata when present
    checkpoint_classes = checkpoint.get("classes")

    if checkpoint_classes is not None:
        if checkpoint_classes != CLASS_NAMES:
            raise RuntimeError(
                "Checkpoint class order does not match API class order. "
                f"Checkpoint={checkpoint_classes}, API={CLASS_NAMES}"
            )

    checkpoint_mapping = checkpoint.get(
        "class_to_idx"
    )

    if checkpoint_mapping is not None:
        if checkpoint_mapping != CLASS_TO_IDX:
            raise RuntimeError(
                "Checkpoint class mapping does not match API mapping."
            )

    model = build_model()

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    logger.info(
        "LungCare V2 loaded successfully on %s",
        DEVICE,
    )

    return model


# -------------------------------------------------------------------------
# V2 preprocessing — EXACT evaluation preprocessing
# -------------------------------------------------------------------------

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def preprocess_image(
    image: Image.Image,
) -> torch.Tensor:

    image = image.convert("RGB")

    tensor = IMAGE_TRANSFORM(image)

    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)


# -------------------------------------------------------------------------
# DICOM conversion
# -------------------------------------------------------------------------

def load_dicom_as_pil(
    file_bytes: bytes,
) -> Image.Image:

    if not DICOM_SUPPORTED:

        raise HTTPException(
            status_code=400,
            detail=(
                "DICOM support is unavailable. "
                "Install pydicom."
            ),
        )

    try:

        ds = pydicom.dcmread(
            io.BytesIO(file_bytes),
            force=True,
        )

        pixels = ds.pixel_array.astype(
            np.float32
        )

        # Convert stored pixels → Hounsfield Units
        slope = float(
            getattr(
                ds,
                "RescaleSlope",
                1.0,
            )
        )

        intercept = float(
            getattr(
                ds,
                "RescaleIntercept",
                0.0,
            )
        )

        hu = (
            pixels * slope
            + intercept
        )

        # Standard lung window
        center = -600.0
        width = 1500.0

        low = center - width / 2
        high = center + width / 2

        hu = np.clip(
            hu,
            low,
            high,
        )

        image = (
            (hu - low)
            / (high - low)
            * 255.0
        ).astype(np.uint8)

        return Image.fromarray(
            image
        ).convert("RGB")

    except Exception as exc:

        logger.exception(
            "Could not process DICOM"
        )

        raise HTTPException(
            status_code=422,
            detail=f"Could not process DICOM: {exc}",
        )


# -------------------------------------------------------------------------
# Response schemas
# -------------------------------------------------------------------------

class PredictionResult(BaseModel):

    prediction: str = Field(
        ...,
        description="Top predicted class",
    )

    confidence: float = Field(
        ...,
        description=(
            "Uncalibrated softmax score for the "
            "predicted class."
        ),
    )

    probabilities: Dict[str, float]

    review_flag: str

    recommendation: str

    modality: str

    inference_time_ms: float

    disclaimer: str = (
        "Research decision-support output only. "
        "This prediction is not a standalone diagnosis "
        "and requires qualified clinical review."
    )


class HealthStatus(BaseModel):

    status: str

    model_available: bool

    model_loaded: bool

    device: str

    dicom_support: bool


class ModelInfo(BaseModel):

    model: str

    version: str

    architecture: str

    classes: list[str]

    image_size: int

    checkpoint_epoch: Optional[int]

    validation_macro_f1: Optional[float]

    decision_rule: str

    clinical_status: str


class ExplanationResult(BaseModel):

    prediction: str

    confidence: float

    probabilities: Dict[str, float]

    explained_class: str

    review_flag: str

    recommendation: str

    heatmap_png_base64: str = Field(
        ...,
        description=(
            "PNG Grad-CAM overlay encoded as a base64 string. "
            "The frontend can display it using a data:image/png;base64 URI."
        ),
    )

    modality: str

    inference_time_ms: float

    disclaimer: str = (
        "Grad-CAM is an interpretability aid only. Highlighted regions do not "
        "prove that pathology is present and must not be interpreted as lesion "
        "segmentation or localization ground truth."
    )


# -------------------------------------------------------------------------
# Review flag
# -------------------------------------------------------------------------

def get_review_flag(
    prediction: str,
) -> tuple[str, str]:

    if prediction == "malignant":

        return (
            "URGENT_REVIEW",
            (
                "Model output favors the malignant class. "
                "Qualified radiology review is required."
            ),
        )

    if prediction == "benign":

        return (
            "REVIEW",
            (
                "Model output favors the benign class. "
                "Qualified radiology review is required."
            ),
        )

    return (
        "ROUTINE_REVIEW",
        (
            "Model output favors the normal class. "
            "Clinical interpretation must still consider "
            "the complete imaging study and patient context."
        ),
    )


# -------------------------------------------------------------------------
# Health endpoint
# -------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthStatus,
    tags=["System"],
)
async def health_check():

    model_available = MODEL_PATH.exists()

    model_loaded = False

    if model_available:

        try:
            load_model()
            model_loaded = True

        except Exception:
            logger.exception(
                "Model health check failed"
            )

    return HealthStatus(
        status=(
            "healthy"
            if model_loaded
            else "degraded"
        ),
        model_available=model_available,
        model_loaded=model_loaded,
        device=str(DEVICE),
        dicom_support=DICOM_SUPPORTED,
    )


# -------------------------------------------------------------------------
# Model information
# -------------------------------------------------------------------------

@app.get(
    "/model/info",
    response_model=ModelInfo,
    tags=["System"],
)
async def model_info():

    if not MODEL_PATH.exists():

        raise HTTPException(
            status_code=503,
            detail="CT model checkpoint unavailable.",
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    return ModelInfo(
        model="LungCare CT V2",
        version="2.0",
        architecture="EfficientNet-B4",
        classes=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        checkpoint_epoch=checkpoint.get(
            "epoch"
        ),
        validation_macro_f1=checkpoint.get(
            "best_val_macro_f1"
        ),
        decision_rule="softmax argmax",
        clinical_status=(
            "Research / decision-support prototype; "
            "not independently clinically validated."
        ),
    )


# -------------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResult,
    tags=["Prediction"],
)
async def predict(
    file: UploadFile = File(
        ...,
        description=(
            "Lung CT image: PNG/JPEG/TIFF/DICOM"
        ),
    ),
):

    model = load_model()

    file_bytes = await file.read()

    if not file_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="File too large (maximum 50 MB).",
        )

    start = time.perf_counter()

    filename = (
        file.filename or ""
    ).lower()

    try:

        if filename.endswith(".dcm"):

            image = load_dicom_as_pil(
                file_bytes
            )

        else:

            image = Image.open(
                io.BytesIO(file_bytes)
            )

            image.load()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
    ):

        raise HTTPException(
            status_code=422,
            detail="Unsupported or invalid image file.",
        )


    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    try:

        tensor = preprocess_image(
            image
        )

        with torch.inference_mode():

            logits = model(
                tensor
            )

            probabilities = F.softmax(
                logits,
                dim=1,
            )[0]

    except Exception:

        logger.exception(
            "Model inference failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Model inference failed.",
        )


    # ---------------------------------------------------------
    # Decision rule
    #
    # IMPORTANT:
    # This exactly matches V2 evaluation.
    # No malignant threshold override.
    # ---------------------------------------------------------

    predicted_idx = int(
        probabilities.argmax().item()
    )

    prediction = CLASS_NAMES[
        predicted_idx
    ]

    confidence = float(
        probabilities[
            predicted_idx
        ].item()
    )

    probability_dict = {

        class_name: round(
            float(probabilities[i].item()),
            4,
        )

        for i, class_name
        in enumerate(CLASS_NAMES)
    }


    review_flag, recommendation = (
        get_review_flag(
            prediction
        )
    )


    elapsed_ms = (
        time.perf_counter()
        - start
    ) * 1000


    logger.info(
        "Prediction=%s score=%.4f time=%.1fms",
        prediction,
        confidence,
        elapsed_ms,
    )


    return PredictionResult(
        prediction=prediction,
        confidence=round(
            confidence,
            4,
        ),
        probabilities=probability_dict,
        review_flag=review_flag,
        recommendation=recommendation,
        modality="ct",
        inference_time_ms=round(
            elapsed_ms,
            2,
        ),
    )


# -------------------------------------------------------------------------
# Grad-CAM explanation
# -------------------------------------------------------------------------

@app.post(
    "/explain",
    response_model=ExplanationResult,
    tags=["Explainability"],
)
async def explain(
    file: UploadFile = File(
        ...,
        description=(
            "Lung CT image for V2 prediction and Grad-CAM explanation: "
            "PNG/JPEG/TIFF/DICOM"
        ),
    ),
):

    model = load_model()

    file_bytes = await file.read()

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large (maximum 50 MB).",
        )

    start = time.perf_counter()

    filename = (file.filename or "").lower()

    try:
        if filename.endswith(".dcm"):
            image = load_dicom_as_pil(file_bytes)
        else:
            image = Image.open(io.BytesIO(file_bytes))
            image.load()
            image = image.convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=422,
            detail="Unsupported or invalid image file.",
        )

    try:
        tensor = preprocess_image(image)

        # First reproduce the normal V2 prediction exactly.
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = F.softmax(logits, dim=1)[0]

        predicted_idx = int(probabilities.argmax().item())
        prediction = CLASS_NAMES[predicted_idx]
        confidence = float(probabilities[predicted_idx].item())

        probability_dict = {
            class_name: round(float(probabilities[i].item()), 4)
            for i, class_name in enumerate(CLASS_NAMES)
        }

        review_flag, recommendation = get_review_flag(prediction)

        # EfficientNet-B4 final convolutional feature stage.
        target_layer = model.features[-1]

        gradcam = GradCAM(
            model=model,
            target_layer=target_layer,
        )

        try:
            heatmap = gradcam.generate(
                tensor,
                predicted_idx,
            )
        finally:
            gradcam.close()

        overlay = create_overlay(
            image,
            heatmap,
        )

        encoded_heatmap = image_to_base64(overlay)

    except HTTPException:
        raise

    except Exception:
        logger.exception("Grad-CAM explanation failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction or Grad-CAM explanation failed.",
        )

    elapsed_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "Explain prediction=%s score=%.4f time=%.1fms",
        prediction,
        confidence,
        elapsed_ms,
    )

    return ExplanationResult(
        prediction=prediction,
        confidence=round(confidence, 4),
        probabilities=probability_dict,
        explained_class=prediction,
        review_flag=review_flag,
        recommendation=recommendation,
        heatmap_png_base64=encoded_heatmap,
        modality="ct",
        inference_time_ms=round(elapsed_ms, 2),
    )


# -------------------------------------------------------------------------
# Dedicated DICOM endpoint
# -------------------------------------------------------------------------

@app.post(
    "/predict/dicom",
    response_model=PredictionResult,
    tags=["Prediction"],
)
async def predict_dicom(
    file: UploadFile = File(
        ...,
        description="Single CT DICOM slice",
    ),
):

    return await predict(
        file=file
    )


# -------------------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------------------

if __name__ == "__main__":

    uvicorn.run(
        "api.server:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )