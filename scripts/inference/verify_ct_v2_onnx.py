from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "export"
    / "lungcare_ct_v2.onnx"
)

IMAGE_PATH = (
    PROJECT_ROOT
    / "data_final"
    / "ct"
    / "test"
    / "benign"
    / "Bengin case (10).jpg"
)

CLASSES = [
    "benign",
    "malignant",
    "normal",
]


transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def softmax(x):
    x = x - np.max(
        x,
        axis=1,
        keepdims=True
    )

    exp = np.exp(x)

    return exp / exp.sum(
        axis=1,
        keepdims=True
    )


def main():
    image = Image.open(
        IMAGE_PATH
    ).convert("RGB")

    tensor = (
        transform(image)
        .unsqueeze(0)
        .numpy()
        .astype(np.float32)
    )

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=[
            "CPUExecutionProvider"
        ],
    )

    logits = session.run(
        ["logits"],
        {"image": tensor},
    )[0]

    probabilities = softmax(
        logits
    )[0]

    prediction = int(
        probabilities.argmax()
    )

    print("=" * 60)
    print("LUNGCARE V2 ONNX TEST")
    print("=" * 60)

    for i, cls in enumerate(CLASSES):
        print(
            f"{cls:<12}: "
            f"{probabilities[i]:.4f}"
        )

    print(
        "\nPrediction:",
        CLASSES[prediction]
    )


if __name__ == "__main__":
    main()