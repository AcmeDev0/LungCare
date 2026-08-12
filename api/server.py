"""
=============================================================================
Lung Cancer Detector — Clinical Inference API
FastAPI deployment server for health practitioners
=============================================================================

Usage:
    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /predict          — Upload image, get prediction
    GET  /health           — Health check
    GET  /model/info       — Model metadata
    POST /predict/dicom    — DICOM file support

Security Notes:
    - All uploads are processed in-memory and NOT stored
    - HIPAA: No PHI is logged
    - Accepts: DICOM (.dcm), PNG, JPEG, TIFF
=============================================================================
"""

import io
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel, Field
from torchvision import models, transforms

# DICOM support (optional — install with: pip install pydicom)
try:
    import pydicom

    DICOM_SUPPORTED = True
except ImportError:
    DICOM_SUPPORTED = False

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Lung Cancer Detection API",
    description="""
    AI-powered lung cancer screening assistant for health practitioners.

    **Important Clinical Disclaimer:**
    This tool is intended as a decision-support aid only. All predictions must
    be reviewed and confirmed by a qualified radiologist or oncologist.
    This system is NOT a replacement for clinical judgment.
    """,
    version="1.0.0",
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


# ─────────────────────────────────────────────────────────────────────────────
# Model Definition (matches training exactly)
# ─────────────────────────────────────────────────────────────────────────────
class LungCancerClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, dropout_rate: float = 0.4):
        super().__init__()
        self.backbone = models.efficientnet_b4(weights=None)
        # Cast to int explicitly to satisfy type checker
        in_features = int(self.backbone.classifier[1].in_features)  # type: ignore[arg-type]
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)  # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("models/export")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# IMPORTANT: must match ImageFolder alphabetical order from training
CLASS_NAMES = ["benign", "malignant", "normal"]

IMAGE_SIZE = 224
MALIGNANT_THRESHOLD = 0.35  # Lower threshold — prioritise sensitivity


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading (cached after first load)
# ─────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def load_model(modality: str) -> Optional[LungCancerClassifier]:
    model_path = MODEL_DIR / f"lung_cancer_{modality}.pth"
    if not model_path.exists():
        logger.warning(f"Model not found: {model_path}")
        return None
    model = LungCancerClassifier(num_classes=3).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    logger.info(f"Model loaded: {modality} → {DEVICE}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_image(image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    image = image.convert("RGB")
    img_tensor: torch.Tensor = cast(torch.Tensor, transform(image))
    return img_tensor.unsqueeze(0).to(DEVICE)


def load_dicom_as_pil(file_bytes: bytes) -> Image.Image:
    if not DICOM_SUPPORTED:
        raise HTTPException(
            status_code=400,
            detail="DICOM support not installed. Run: pip install pydicom",
        )
    ds = pydicom.dcmread(io.BytesIO(file_bytes))
    arr = ds.pixel_array.astype(np.float32)
    window_center = float(getattr(ds, "WindowCenter", -600))
    window_width = float(getattr(ds, "WindowWidth", 1500))
    lo = window_center - window_width / 2
    hi = window_center + window_width / 2
    arr = np.clip(arr, lo, hi)
    arr = ((arr - lo) / (hi - lo) * 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


# ─────────────────────────────────────────────────────────────────────────────
# Response Models
# ─────────────────────────────────────────────────────────────────────────────
class PredictionResult(BaseModel):
    prediction: str = Field(..., description="Top predicted class")
    confidence: float = Field(..., description="Confidence score (0–1)")
    probabilities: dict = Field(..., description="Per-class probabilities")
    risk_level: str = Field(..., description="LOW | MODERATE | HIGH")
    recommendation: str = Field(..., description="Suggested clinical action")
    disclaimer: str = Field(
        default=(
            "This result is AI-generated and must be reviewed by a qualified "
            "radiologist or pulmonologist before any clinical decision is made."
        )
    )
    modality: str
    inference_time_ms: float


class HealthStatus(BaseModel):
    status: str
    models_available: dict
    device: str
    dicom_support: bool


# ─────────────────────────────────────────────────────────────────────────────
# Risk Stratification
# ─────────────────────────────────────────────────────────────────────────────
def get_risk_level(prediction: str, malignant_prob: float) -> tuple:
    if prediction == "normal":
        return "LOW", (
            "No suspicious findings detected. "
            "Continue standard screening protocol. "
            "Annual low-dose CT recommended for high-risk individuals."
        )
    elif prediction == "benign":
        return "MODERATE", (
            "Benign nodule characteristics detected. "
            "Short-interval follow-up recommended (3–6 months CT). "
            "Radiologist review advised."
        )
    elif prediction == "malignant":
        if malignant_prob >= 0.7:
            return "HIGH", (
                "HIGH suspicion for malignancy. "
                "Immediate referral to pulmonology/oncology recommended. "
                "PET-CT or biopsy may be indicated. "
                "URGENT radiologist review required."
            )
        else:
            return "HIGH", (
                "Elevated suspicion for malignancy. "
                "Prompt radiologist review required. "
                "Consider additional imaging or tissue sampling."
            )
    return "UNKNOWN", "Manual radiologist review required."


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthStatus, tags=["System"])
async def health_check():
    """Check API and model availability."""
    return HealthStatus(
        status="healthy",
        models_available={
            "ct": (MODEL_DIR / "lung_cancer_ct.pth").exists(),
            "xray": (MODEL_DIR / "lung_cancer_xray.pth").exists(),
        },
        device=str(DEVICE),
        dicom_support=DICOM_SUPPORTED,
    )


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict(
    file: UploadFile = File(..., description="Lung CT or X-ray image (PNG/JPG/DICOM)"),
    modality: str = "ct",
):
    """
    Analyse a lung image and return cancer risk prediction.

    - **file**: Upload a lung CT scan or chest X-ray
    - **modality**: `ct` (default) or `xray`
    """
    if modality not in ["ct", "xray"]:
        raise HTTPException(status_code=400, detail="modality must be 'ct' or 'xray'")

    model = load_model(modality)
    if model is None:
        raise HTTPException(
            status_code=503, detail=f"Model for modality '{modality}' is not available."
        )

    file_bytes = await file.read()
    if len(file_bytes) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")

    t0 = time.time()
    try:
        filename = (file.filename or "").lower()
        if filename.endswith(".dcm"):
            pil_image = load_dicom_as_pil(file_bytes)
        else:
            pil_image = Image.open(io.BytesIO(file_bytes))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not read image: {e}")

    try:
        tensor = preprocess_image(pil_image)
        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Model inference failed")

    inference_ms = (time.time() - t0) * 1000
    malignant_prob = float(probs[CLASS_NAMES.index("malignant")])

    if malignant_prob >= MALIGNANT_THRESHOLD:
        prediction = "malignant"
        confidence = malignant_prob
    else:
        prediction = CLASS_NAMES[int(np.argmax(probs))]
        confidence = float(np.max(probs))

    risk_level, recommendation = get_risk_level(prediction, malignant_prob)
    prob_dict = {cls: round(float(p), 4) for cls, p in zip(CLASS_NAMES, probs)}

    logger.info(
        f"Prediction: {prediction} | Confidence: {confidence:.3f} | "
        f"Risk: {risk_level} | {inference_ms:.1f}ms"
    )

    return PredictionResult(
        prediction=prediction,
        confidence=round(confidence, 4),
        probabilities=prob_dict,
        risk_level=risk_level,
        recommendation=recommendation,
        modality=modality,
        inference_time_ms=round(inference_ms, 2),
    )


@app.post("/predict/dicom", tags=["Prediction"])
async def predict_dicom(
    file: UploadFile = File(..., description="DICOM CT file (.dcm)")
):
    """Dedicated endpoint for DICOM files (automatically uses CT model)."""
    return await predict(file=file, modality="ct")


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
