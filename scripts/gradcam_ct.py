"""
LungCare CT Grad-CAM
--------------------
Explainability utility for the existing EfficientNet-B4 CT classifier.

Uses the SAME model architecture and validation preprocessing as train.py.
Class mapping follows torchvision.datasets.ImageFolder:

    0 = benign
    1 = malignant
    2 = normal

Usage:
    python scripts/gradcam_ct.py --image "Data/ct/val/benign/Bengin case (7).jpg"

Target a specific class:
    python scripts/gradcam_ct.py --image "..." --target benign

Target the model's predicted class:
    python scripts/gradcam_ct.py --image "..." --target predicted

Process a whole folder:
    python scripts/gradcam_ct.py --folder "Data/ct/val/benign" --target predicted
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


CLASS_NAMES = ["benign", "malignant", "normal"]
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    NORMALIZE,
])


class LungCancerClassifier(nn.Module):
    """Exact EfficientNet-B4 architecture used by the existing training code."""

    def __init__(self, num_classes=3, dropout_rate=0.4):
        super().__init__()

        self.backbone = models.efficientnet_b4(
            weights=None
        )

        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def load_model(model_path: Path):
    model = LungCancerClassifier().to(DEVICE)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=False,
    )

    # Supports both the exported state_dict and training checkpoints.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


def load_image(image_path: Path):
    image = Image.open(image_path).convert("RGB")

    # Exact validation preprocessing used during model evaluation.
    input_tensor = VAL_TRANSFORM(image).unsqueeze(0).to(DEVICE)

    # RGB image in [0, 1] for Grad-CAM overlay.
    display_image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    display_array = np.asarray(display_image).astype(np.float32) / 255.0

    return input_tensor, display_array


def predict(model, input_tensor):
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_idx = int(torch.argmax(probabilities).item())

    return predicted_idx, probabilities.cpu().numpy()


def explain_image(model, image_path, output_path, target_name="predicted"):
    input_tensor, display_array = load_image(image_path)

    predicted_idx, probabilities = predict(model, input_tensor)

    if target_name == "predicted":
        target_idx = predicted_idx
    else:
        if target_name not in CLASS_NAMES:
            raise ValueError(
                f"Unknown target '{target_name}'. "
                f"Choose predicted, benign, malignant, or normal."
            )
        target_idx = CLASS_NAMES.index(target_name)

    # Final convolutional feature map of EfficientNet-B4.
    # This is the last spatial feature representation before the classifier.
    target_layers = [model.backbone.features[-1]]

    targets = [ClassifierOutputTarget(target_idx)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
        )[0]

    visualization = show_cam_on_image(
        display_array,
        grayscale_cam,
        use_rgb=True,
    )

    # Save overlay.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(visualization).save(output_path)

    print("\n" + "=" * 60)
    print(f"Image:       {image_path}")
    print(f"Prediction:  {CLASS_NAMES[predicted_idx]}")
    print(f"Confidence:  {probabilities[predicted_idx]:.4f}")
    print(f"CAM target:  {CLASS_NAMES[target_idx]}")
    print("-" * 60)

    for idx, name in enumerate(CLASS_NAMES):
        print(f"{name:10s}: {probabilities[idx]:.4f}")

    print("-" * 60)
    print(f"Saved CAM:   {output_path}")
    print("=" * 60)


def find_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(
        p for p in Path(folder).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM explanations for LungCare CT predictions."
    )

    parser.add_argument(
        "--image",
        type=Path,
        help="Path to one CT image."
    )

    parser.add_argument(
        "--folder",
        type=Path,
        help="Folder of CT images to process recursively."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/export/lung_cancer_ct.pth"),
        help="Path to the exported PyTorch model."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/metrics/gradcam"),
        help="Output directory for Grad-CAM images."
    )

    parser.add_argument(
        "--target",
        choices=["predicted", "benign", "malignant", "normal"],
        default="predicted",
        help="Class for which Grad-CAM should be generated."
    )

    args = parser.parse_args()

    if not args.image and not args.folder:
        parser.error("Provide either --image or --folder.")

    if args.image and args.folder:
        parser.error("Use --image OR --folder, not both.")

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model not found: {args.model}\n"
            "Check that models/export/lung_cancer_ct.pth exists."
        )

    print(f"Device: {DEVICE}")
    print(f"Loading model: {args.model}")

    model = load_model(args.model)

    if args.image:
        images = [args.image]
    else:
        images = find_images(args.folder)

    if not images:
        raise FileNotFoundError("No supported image files found.")

    for image_path in images:
        # Keep the original filename and target in the output name.
        suffix = f"_cam_{args.target}.png"
        output_path = args.output / f"{image_path.stem}{suffix}"

        try:
            explain_image(
                model=model,
                image_path=image_path,
                output_path=output_path,
                target_name=args.target,
            )
        except Exception as exc:
            print(f"\nERROR processing {image_path}: {exc}")


if __name__ == "__main__":
    main()
