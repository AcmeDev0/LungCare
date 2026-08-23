import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "checkpoints" / "lungcare_ct_v2_best.pth"

DATA_ROOT = PROJECT_ROOT / "data_final" / "ct"

OUTPUT_DIR = PROJECT_ROOT / "models" / "calibration"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "ct_v2_temperature.json"

CLASSES = [
    "benign",
    "malignant",
    "normal",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


def get_loader(split):

    dataset = datasets.ImageFolder(
        DATA_ROOT / split,
        transform=TRANSFORM,
    )

    return DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )


@torch.no_grad()
def collect_logits(
    model,
    loader,
):

    logits_list = []
    labels_list = []

    for images, labels in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        logits_list.append(outputs.cpu())

        labels_list.append(labels)

    return (
        torch.cat(logits_list),
        torch.cat(labels_list),
    )


def brier_score(
    logits,
    labels,
    temperature=1.0,
):

    probs = F.softmax(
        logits / temperature,
        dim=1,
    )

    targets = F.one_hot(
        labels,
        num_classes=3,
    ).float()

    return float(
        torch.mean(
            torch.sum(
                (probs - targets) ** 2,
                dim=1,
            )
        )
    )


def expected_calibration_error(
    logits,
    labels,
    temperature=1.0,
    bins=10,
):

    probs = F.softmax(
        logits / temperature,
        dim=1,
    )

    confidence, predictions = probs.max(dim=1)

    accuracy = predictions.eq(labels)

    ece = torch.zeros(1)

    boundaries = torch.linspace(
        0,
        1,
        bins + 1,
    )

    for lower, upper in zip(
        boundaries[:-1],
        boundaries[1:],
    ):

        mask = (confidence > lower) & (confidence <= upper)

        proportion = mask.float().mean()

        if proportion.item() > 0:

            bin_accuracy = accuracy[mask].float().mean()

            bin_confidence = confidence[mask].mean()

            ece += torch.abs(bin_confidence - bin_accuracy) * proportion

    return float(ece.item())


def evaluate(
    logits,
    labels,
    temperature,
):

    nll = F.cross_entropy(
        logits / temperature,
        labels,
    ).item()

    return {
        "nll": float(nll),
        "brier": brier_score(
            logits,
            labels,
            temperature,
        ),
        "ece": expected_calibration_error(
            logits,
            labels,
            temperature,
        ),
    }


def main():

    print("=" * 65)
    print("LUNGCARE V2 TEMPERATURE CALIBRATION")
    print("=" * 65)

    model = build_model().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()

    val_loader = get_loader("val")

    test_loader = get_loader("test")

    print("\nCollecting validation logits...")

    val_logits, val_labels = collect_logits(
        model,
        val_loader,
    )

    print("Collecting test logits...")

    test_logits, test_labels = collect_logits(
        model,
        test_loader,
    )

    # ----------------------------------------
    # Learn one scalar temperature
    # ----------------------------------------

    temperature = nn.Parameter(torch.ones(1))

    optimizer = torch.optim.LBFGS(
        [temperature],
        lr=0.01,
        max_iter=100,
    )

    def closure():

        optimizer.zero_grad()

        loss = F.cross_entropy(
            val_logits / temperature.clamp(min=0.05),
            val_labels,
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    learned_temperature = float(temperature.detach().clamp(min=0.05).item())

    print(f"\nLearned temperature: " f"{learned_temperature:.4f}")

    val_before = evaluate(
        val_logits,
        val_labels,
        1.0,
    )

    val_after = evaluate(
        val_logits,
        val_labels,
        learned_temperature,
    )

    test_before = evaluate(
        test_logits,
        test_labels,
        1.0,
    )

    test_after = evaluate(
        test_logits,
        test_labels,
        learned_temperature,
    )

    result = {
        "model": "LungCare CT V2",
        "temperature": (learned_temperature),
        "validation": {
            "before": val_before,
            "after": val_after,
        },
        "test": {
            "before": test_before,
            "after": test_after,
        },
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
        )

    print("\nVALIDATION")
    print("Before:", val_before)
    print("After :", val_after)

    print("\nTEST")
    print("Before:", test_before)
    print("After :", test_after)

    print(f"\nSaved → {OUTPUT_FILE}")

    print("=" * 65)


if __name__ == "__main__":
    main()
