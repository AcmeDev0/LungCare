import argparse
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B4_Weights

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    average_precision_score,
)


CLASSES = ["benign", "malignant", "normal"]
CLASS_TO_IDX = {
    "benign": 0,
    "malignant": 1,
    "normal": 2,
}

SEED = 42


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms():

    train_transform = transforms.Compose([
        # Integer Resize preserves aspect ratio
        transforms.Resize(256),

        transforms.RandomCrop(224),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(10),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.04, 0.04),
            scale=(0.95, 1.05),
        ),

        transforms.ColorJitter(
            brightness=0.08,
            contrast=0.08,
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return train_transform, eval_transform


def create_sampler(dataset):

    counts = Counter(dataset.targets)

    class_weights = {
        class_id: 1.0 / count
        for class_id, count in counts.items()
    }

    sample_weights = [
        class_weights[target]
        for target in dataset.targets
    ]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True,
    )

    return sampler, counts


def create_loaders(data_dir, batch_size, num_workers):

    train_transform, eval_transform = get_transforms()

    train_dataset = datasets.ImageFolder(
        data_dir / "train",
        transform=train_transform,
    )

    val_dataset = datasets.ImageFolder(
        data_dir / "val",
        transform=eval_transform,
    )

    test_dataset = datasets.ImageFolder(
        data_dir / "test",
        transform=eval_transform,
    )

    if train_dataset.class_to_idx != CLASS_TO_IDX:
        raise RuntimeError(
            f"Unexpected class mapping: "
            f"{train_dataset.class_to_idx}"
        )

    sampler, counts = create_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset,
        val_dataset,
        test_dataset,
        counts,
    )


def build_model():

    weights = EfficientNet_B4_Weights.DEFAULT

    model = models.efficientnet_b4(
        weights=weights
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


def freeze_backbone(model):

    for param in model.features.parameters():
        param.requires_grad = False


def unfreeze_backbone(model):

    for param in model.features.parameters():
        param.requires_grad = True


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
):

    model.train()

    running_loss = 0
    predictions = []
    targets = []

    use_amp = device.type == "cuda"

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        running_loss += (
            loss.item() * images.size(0)
        )

        preds = outputs.argmax(dim=1)

        predictions.extend(
            preds.detach().cpu().numpy()
        )

        targets.extend(
            labels.detach().cpu().numpy()
        )

    loss = running_loss / len(loader.dataset)

    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0,
    )

    accuracy = accuracy_score(
        targets,
        predictions
    )

    return loss, accuracy, macro_f1


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0

    y_true = []
    y_pred = []
    y_prob = []

    for images, labels in loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(outputs, labels)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predictions = probabilities.argmax(
            dim=1
        )

        running_loss += (
            loss.item() * images.size(0)
        )

        y_true.extend(
            labels.cpu().numpy()
        )

        y_pred.extend(
            predictions.cpu().numpy()
        )

        y_prob.extend(
            probabilities.cpu().numpy()
        )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    loss = running_loss / len(loader.dataset)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    try:
        macro_auc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        macro_auc = None

    try:
        y_binary = np.eye(3)[y_true]

        macro_ap = average_precision_score(
            y_binary,
            y_prob,
            average="macro",
        )

    except ValueError:
        macro_ap = None

    # Malignant one-vs-rest
    malignant_true = (
        y_true == CLASS_TO_IDX["malignant"]
    ).astype(int)

    malignant_pred = (
        y_pred == CLASS_TO_IDX["malignant"]
    ).astype(int)

    tn = np.sum(
        (malignant_true == 0)
        & (malignant_pred == 0)
    )

    fp = np.sum(
        (malignant_true == 0)
        & (malignant_pred == 1)
    )

    fn = np.sum(
        (malignant_true == 1)
        & (malignant_pred == 0)
    )

    tp = np.sum(
        (malignant_true == 1)
        & (malignant_pred == 1)
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    metrics = {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),

        "macro_roc_auc": (
            float(macro_auc)
            if macro_auc is not None
            else None
        ),

        "macro_average_precision": (
            float(macro_ap)
            if macro_ap is not None
            else None
        ),

        "classification_report": report,

        "confusion_matrix": cm.tolist(),

        "malignant": {
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
        },
    }

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data_final/ct"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "models/experiments/ct_v2"
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    seed_everything(SEED)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("LUNGCARE CT V2 TRAINING")
    print("=" * 70)

    print(f"Device: {device}")
    print(f"Dataset: {args.data_dir}")

    (
        train_loader,
        val_loader,
        test_loader,
        train_dataset,
        val_dataset,
        test_dataset,
        counts,
    ) = create_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
    )

    print("\nDataset:")
    print(f"Train: {len(train_dataset)}")
    print(f"Val  : {len(val_dataset)}")
    print(f"Test : {len(test_dataset)}")

    print("\nTraining class distribution:")

    for idx, count in sorted(counts.items()):
        print(
            f"{CLASSES[idx]:<12}: {count}"
        )

    model = build_model().to(device)

    # WeightedRandomSampler is already balancing
    # classes, so use ordinary CrossEntropyLoss.
    criterion = nn.CrossEntropyLoss()

    freeze_backbone(model)

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=1e-4,
        weight_decay=1e-4,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    best_macro_f1 = -1
    patience = 0
    early_stop_patience = 10

    history = []

    best_model_path = (
        args.output_dir /
        "lungcare_ct_v2_best.pth"
    )

    for epoch in range(1, args.epochs + 1):

        if epoch == args.freeze_epochs + 1:

            print("\nUnfreezing EfficientNet backbone...")

            unfreeze_backbone(model)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-5,
                weight_decay=1e-4,
            )

        train_loss, train_acc, train_f1 = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler,
            )
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        print(
            f"\nEpoch {epoch:02d}/{args.epochs}"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | "
            f"Macro-F1: {train_f1:.4f}"
        )

        print(
            f"Val Loss: "
            f"{val_metrics['loss']:.4f} | "
            f"Acc: "
            f"{val_metrics['accuracy']:.4f} | "
            f"Balanced Acc: "
            f"{val_metrics['balanced_accuracy']:.4f} | "
            f"Macro-F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )

        benign = (
            val_metrics[
                "classification_report"
            ]["benign"]
        )

        malignant = (
            val_metrics[
                "classification_report"
            ]["malignant"]
        )

        print(
            f"Benign recall: "
            f"{benign['recall']:.4f} | "
            f"F1: {benign['f1-score']:.4f}"
        )

        print(
            f"Malignant recall: "
            f"{malignant['recall']:.4f} | "
            f"F1: {malignant['f1-score']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "validation": val_metrics,
        })

        current_f1 = (
            val_metrics["macro_f1"]
        )

        if current_f1 > best_macro_f1:

            best_macro_f1 = current_f1
            patience = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict":
                        model.state_dict(),

                    "class_to_idx":
                        CLASS_TO_IDX,

                    "classes":
                        CLASSES,

                    "image_size": 224,

                    "best_val_macro_f1":
                        best_macro_f1,
                },
                best_model_path,
            )

            print(
                f"✓ Best model saved "
                f"(Macro-F1="
                f"{best_macro_f1:.4f})"
            )

        else:

            patience += 1

            print(
                f"Early stopping patience: "
                f"{patience}/"
                f"{early_stop_patience}"
            )

            if patience >= early_stop_patience:

                print(
                    "\nEarly stopping triggered."
                )

                break

    with open(
        args.output_dir /
        "training_history.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            history,
            f,
            indent=2,
        )

    print("\nLoading best model...")

    checkpoint = torch.load(
        best_model_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Test set is touched ONLY here.
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    with open(
        args.output_dir /
        "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            test_metrics,
            f,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print(
        f"Accuracy          : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{test_metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1       : "
        f"{test_metrics['weighted_f1']:.4f}"
    )

    print(
        f"Macro ROC-AUC     : "
        f"{test_metrics['macro_roc_auc']}"
    )

    print(
        f"Macro AP          : "
        f"{test_metrics['macro_average_precision']}"
    )

    print("\nPer-class results:")

    for cls in CLASSES:

        values = (
            test_metrics[
                "classification_report"
            ][cls]
        )

        print(
            f"{cls:<12} "
            f"P={values['precision']:.4f} "
            f"R={values['recall']:.4f} "
            f"F1={values['f1-score']:.4f}"
        )

    print("\nConfusion matrix:")
    print(
        np.array(
            test_metrics["confusion_matrix"]
        )
    )

    print("\nMalignant detection:")

    print(
        f"Sensitivity: "
        f"{test_metrics['malignant']['sensitivity']:.4f}"
    )

    print(
        f"Specificity: "
        f"{test_metrics['malignant']['specificity']:.4f}"
    )

    print(
        f"\nBest model → "
        f"{best_model_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()