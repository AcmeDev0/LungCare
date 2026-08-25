"""
=============================================================================
LungCare CT — ONNX Inference API

Deployment-oriented FastAPI backend using ONNX Runtime.

Run:
    uvicorn api.server_onnx:app --host 127.0.0.1 --port 8001 --reload

Endpoints:
    GET  /health
    GET  /model/info
    POST /predict
    POST /predict/dicom

Research / decision-support prototype only.
=============================================================================
"""

import io
import json
import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
)
from fastapi.middleware.cors import (
    CORSMiddleware,
)
from PIL import (
    Image,
    UnidentifiedImageError,
)
from pydantic import (
    BaseModel,
    Field,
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
    format=("%(asctime)s [%(levelname)s] " "%(name)s: %(message)s"),
)

logger = logging.getLogger("lungcare.onnx.api")


# -------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "export" / "lungcare_ct_v2.onnx"

MODEL_DATA_PATH = PROJECT_ROOT / "models" / "export" / "lungcare_ct_v2.onnx.data"

CALIBRATION_PATH = PROJECT_ROOT / "models" / "calibration" / "ct_v2_temperature.json"


# -------------------------------------------------------------------------
# Model metadata
# -------------------------------------------------------------------------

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

DEFAULT_TEMPERATURE = 1.0


# -------------------------------------------------------------------------
# FastAPI
# -------------------------------------------------------------------------

app = FastAPI(
    title="LungCare CT ONNX API",
    description=(
        "Deployment-oriented LungCare CT "
        "inference API using ONNX Runtime. "
        "Research and decision-support "
        "prototype only."
    ),
    version="2.0.0-onnx",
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
# Response schemas
# -------------------------------------------------------------------------


class PredictionResult(BaseModel):

    prediction: str

    confidence: float = Field(
        ...,
        description=("Temperature-calibrated " "softmax confidence."),
    )

    probabilities: Dict[str, float]

    review_flag: str

    recommendation: str

    modality: str = "ct"

    inference_time_ms: float

    engine: str = "onnxruntime"

    disclaimer: str = (
        "Research decision-support output only. "
        "This prediction is not a standalone "
        "diagnosis and requires qualified "
        "clinical review."
    )


class HealthStatus(BaseModel):

    status: str

    model_available: bool

    model_data_available: bool

    model_loaded: bool

    inference_provider: str

    dicom_support: bool


class ModelInfo(BaseModel):

    model: str

    version: str

    architecture: str

    runtime: str

    classes: list[str]

    image_size: int

    temperature: float

    calibration_method: str

    decision_rule: str

    clinical_status: str


# -------------------------------------------------------------------------
# Calibration
# -------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_temperature() -> float:

    if not CALIBRATION_PATH.exists():

        logger.warning("Calibration file missing. " "Using temperature=1.0")

        return DEFAULT_TEMPERATURE

    try:

        with open(
            CALIBRATION_PATH,
            "r",
            encoding="utf-8",
        ) as f:

            calibration = json.load(f)

        temperature = float(calibration["temperature"])

        if temperature <= 0:

            raise ValueError("Temperature must be positive.")

        logger.info(
            "Calibration temperature: %.4f",
            temperature,
        )

        return temperature

    except Exception:

        logger.exception("Could not load calibration file.")

        return DEFAULT_TEMPERATURE


# -------------------------------------------------------------------------
# ONNX Runtime
# -------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_session():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(f"ONNX model missing: {MODEL_PATH}")

    logger.info(
        "Loading ONNX model: %s",
        MODEL_PATH,
    )

    session_options = ort.SessionOptions()

    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1

    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    logger.info("ONNX Runtime session loaded.")

    return session


# -------------------------------------------------------------------------
# Image preprocessing
#
# Matches:
# Resize(256)
# CenterCrop(224)
# ToTensor()
# ImageNet normalization
# -------------------------------------------------------------------------


def resize_shorter_edge(
    image: Image.Image,
    target: int = 256,
) -> Image.Image:

    width, height = image.size

    if width <= height:

        new_width = target

        new_height = round(height * target / width)

    else:

        new_height = target

        new_width = round(width * target / height)

    return image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )


def center_crop(
    image: Image.Image,
    size: int = 224,
) -> Image.Image:

    width, height = image.size

    left = int(round((width - size) / 2))

    top = int(round((height - size) / 2))

    right = left + size
    bottom = top + size

    return image.crop(
        (
            left,
            top,
            right,
            bottom,
        )
    )


def preprocess_image(
    image: Image.Image,
) -> np.ndarray:

    image = image.convert("RGB")

    image = resize_shorter_edge(
        image,
        256,
    )

    image = center_crop(
        image,
        IMAGE_SIZE,
    )

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    array = array / 255.0

    mean = np.array(
        [
            0.485,
            0.456,
            0.406,
        ],
        dtype=np.float32,
    )

    std = np.array(
        [
            0.229,
            0.224,
            0.225,
        ],
        dtype=np.float32,
    )

    array = (array - mean) / std

    # HWC -> CHW
    array = np.transpose(
        array,
        (2, 0, 1),
    )

    # Add batch dimension
    array = np.expand_dims(
        array,
        axis=0,
    )

    return np.ascontiguousarray(
        array,
        dtype=np.float32,
    )


# -------------------------------------------------------------------------
# DICOM
# -------------------------------------------------------------------------


def load_dicom_as_pil(
    file_bytes: bytes,
) -> Image.Image:

    if not DICOM_SUPPORTED:

        raise HTTPException(
            status_code=400,
            detail=("DICOM support unavailable."),
        )

    try:

        ds = pydicom.dcmread(
            io.BytesIO(file_bytes),
            force=True,
        )

        pixels = ds.pixel_array.astype(np.float32)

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

        hu = pixels * slope + intercept

        # Fixed lung window
        center = -600.0
        width = 1500.0

        low = center - width / 2

        high = center + width / 2

        hu = np.clip(
            hu,
            low,
            high,
        )

        image = ((hu - low) / (high - low) * 255.0).astype(np.uint8)

        return Image.fromarray(image).convert("RGB")

    except HTTPException:

        raise

    except Exception as exc:

        logger.exception("DICOM processing failed.")

        raise HTTPException(
            status_code=422,
            detail=(f"Could not process " f"DICOM: {exc}"),
        )


# -------------------------------------------------------------------------
# NumPy softmax
# -------------------------------------------------------------------------


def softmax(
    logits: np.ndarray,
) -> np.ndarray:

    logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True,
    )

    exp_values = np.exp(logits)

    return exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True,
    )


# -------------------------------------------------------------------------
# Review logic
# -------------------------------------------------------------------------


def get_review_flag(
    prediction: str,
) -> tuple[str, str]:

    if prediction == "malignant":

        return (
            "URGENT_REVIEW",
            (
                "Model output favors the "
                "malignant class. Qualified "
                "radiology review is required."
            ),
        )

    if prediction == "benign":

        return (
            "REVIEW",
            (
                "Model output favors the "
                "benign class. Qualified "
                "radiology review is required."
            ),
        )

    return (
        "ROUTINE_REVIEW",
        (
            "Model output favors the normal "
            "class. Interpretation must still "
            "consider the complete imaging "
            "study and patient context."
        ),
    )


# -------------------------------------------------------------------------
# Core inference
# -------------------------------------------------------------------------


def run_inference(
    image: Image.Image,
):

    session = load_session()

    tensor = preprocess_image(image)

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {input_name: tensor},
    )

    logits = np.asarray(
        outputs[0],
        dtype=np.float32,
    )

    temperature = load_temperature()

    calibrated_logits = logits / temperature

    probabilities = softmax(calibrated_logits)[0]

    predicted_idx = int(np.argmax(probabilities))

    prediction = CLASS_NAMES[predicted_idx]

    confidence = float(probabilities[predicted_idx])

    probability_dict = {
        class_name: round(
            float(probabilities[i]),
            4,
        )
        for i, class_name in enumerate(CLASS_NAMES)
    }

    return (
        prediction,
        confidence,
        probability_dict,
    )


# -------------------------------------------------------------------------
# Health
# -------------------------------------------------------------------------


@app.get(
    "/health",
    response_model=HealthStatus,
    tags=["System"],
)
async def health():

    model_available = MODEL_PATH.exists()

    model_data_available = MODEL_DATA_PATH.exists()

    model_loaded = False

    if model_available:

        try:

            load_session()

            model_loaded = True

        except Exception:

            logger.exception("ONNX model health " "check failed.")

    return HealthStatus(
        status=("healthy" if model_loaded else "degraded"),
        model_available=(model_available),
        model_data_available=(model_data_available),
        model_loaded=(model_loaded),
        inference_provider=("CPUExecutionProvider"),
        dicom_support=(DICOM_SUPPORTED),
    )


# -------------------------------------------------------------------------
# Model info
# -------------------------------------------------------------------------


@app.get(
    "/model/info",
    response_model=ModelInfo,
    tags=["System"],
)
async def model_info():

    return ModelInfo(
        model="LungCare CT V2",
        version="2.0.0-onnx",
        architecture=("EfficientNet-B4"),
        runtime=("ONNX Runtime"),
        classes=CLASS_NAMES,
        image_size=(IMAGE_SIZE),
        temperature=(load_temperature()),
        calibration_method=("temperature scaling"),
        decision_rule=("calibrated softmax argmax"),
        clinical_status=(
            "Research / decision-support "
            "prototype; not independently "
            "clinically validated."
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
    file: UploadFile = File(...),
):

    file_bytes = await file.read()

    if not file_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(file_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 50 MB.",
        )

    filename = (file.filename or "").lower()

    start = time.perf_counter()

    try:

        if filename.endswith(".dcm"):

            image = load_dicom_as_pil(file_bytes)

        else:

            image = Image.open(io.BytesIO(file_bytes))

            image.load()

            image = image.convert("RGB")

    except HTTPException:

        raise

    except (
        UnidentifiedImageError,
        OSError,
    ):

        raise HTTPException(
            status_code=422,
            detail=("Unsupported or invalid " "image file."),
        )

    try:

        (
            prediction,
            confidence,
            probabilities,
        ) = run_inference(image)

    except Exception:

        logger.exception("ONNX inference failed.")

        raise HTTPException(
            status_code=500,
            detail=("ONNX model inference failed."),
        )

    (
        review_flag,
        recommendation,
    ) = get_review_flag(prediction)

    elapsed_ms = (time.perf_counter() - start) * 1000

    logger.info(
        ("Prediction=%s " "confidence=%.4f " "time=%.1fms"),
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
        probabilities=(probabilities),
        review_flag=(review_flag),
        recommendation=(recommendation),
        inference_time_ms=round(
            elapsed_ms,
            2,
        ),
    )


# -------------------------------------------------------------------------
# DICOM convenience endpoint
# -------------------------------------------------------------------------


@app.post(
    "/predict/dicom",
    response_model=PredictionResult,
    tags=["Prediction"],
)
async def predict_dicom(
    file: UploadFile = File(...),
):

    return await predict(file=file)
