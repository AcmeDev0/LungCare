from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "lungcare_ct_v2_best.pth"

DATA_DIR = PROJECT_ROOT / "data_final" / "ct"

CLASSES = [
    "benign",
    "malignant",
    "normal",
]

CLASS_TO_IDX = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}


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


TRANSFORM = transforms.Compose(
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


def main():

    print("=" * 65)
    print("LUNGCARE V2 LOCAL CHECKPOINT TEST")
    print("=" * 65)

    print(f"\nCheckpoint: {CHECKPOINT_PATH}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found:\n{CHECKPOINT_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    print("\nCheckpoint metadata:")

    print("Epoch:", checkpoint.get("epoch"))

    print("Best validation Macro-F1:", checkpoint.get("best_val_macro_f1"))

    print("Classes:", checkpoint.get("classes"))

    print("Class mapping:", checkpoint.get("class_to_idx"))

    model = build_model().to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    print("\n✓ Model weights loaded successfully")

    # Pick one local test image automatically
    sample_path = None

    for class_name in CLASSES:

        folder = DATA_DIR / "test" / class_name

        if folder.exists():

            images = list(folder.glob("*"))

            if images:
                sample_path = images[0]
                break

    if sample_path is None:

        print("\nNo local test image found.")

        print("Checkpoint verification still passed.")

        return

    print(f"\nTesting image: {sample_path}")

    image = Image.open(sample_path).convert("RGB")

    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_idx = int(probabilities.argmax())

    print("\nPrediction:")

    for i, class_name in enumerate(CLASSES):

        print(f"{class_name:<12}: " f"{probabilities[i].item():.4f}")

    print(f"\nPredicted class: " f"{CLASSES[predicted_idx]}")

    print("\n✓ LOCAL V2 CHECKPOINT READY")
    print("=" * 65)


if __name__ == "__main__":
    main()
