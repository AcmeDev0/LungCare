from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

try:
    import onnxruntime as ort
except ImportError:
    ort = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "lungcare_ct_v2_best.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "models" / "export"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ONNX_PATH = OUTPUT_DIR / "lungcare_ct_v2.onnx"

CLASSES = ["benign", "malignant", "normal"]


def build_model():
    model = models.efficientnet_b4(weights=None)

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


def main():
    print("=" * 65)
    print("LUNGCARE CT V2 → ONNX EXPORT")
    print("=" * 65)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    model = build_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dummy = torch.randn(
        1, 3, 224, 224
    )

    print("\nExporting...")

    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=18,
        do_constant_folding=True,
    )

    print(f"✓ ONNX saved → {ONNX_PATH}")

    # ----------------------------------------------------
    # PyTorch vs ONNX numerical verification
    # ----------------------------------------------------

    if ort is None:
        print("\nonnxruntime not installed.")
        print("Run: pip install onnxruntime")
        return

    with torch.no_grad():
        pytorch_output = model(dummy).numpy()

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"],
    )

    onnx_output = session.run(
        ["logits"],
        {"image": dummy.numpy()},
    )[0]

    max_difference = np.max(
        np.abs(
            pytorch_output
            - onnx_output
        )
    )

    print("\nVerification")
    print("-" * 65)

    print(
        "PyTorch output:",
        pytorch_output
    )

    print(
        "ONNX output   :",
        onnx_output
    )

    print(
        f"Max difference: {max_difference:.8f}"
    )

    if max_difference < 1e-4:
        print("\n✓ ONNX MATCHES PYTORCH")
    else:
        print(
            "\n⚠ Difference larger than expected."
        )

    print("=" * 65)


if __name__ == "__main__":
    main()