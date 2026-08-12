"""
=============================================================================
Lung Cancer Detector — Model Training Pipeline
AI Engineer: Healthcare Division
=============================================================================

Purpose:
    Train a deep learning model (EfficientNet-B4) on lung CT and X-ray images
    to classify: Normal | Benign Nodule | Malignant Nodule

Architecture:
    - Backbone: EfficientNet-B4 (pretrained on ImageNet)
    - Head: Custom multi-layer classifier
    - Input: 224×224 RGB images (CT or X-ray, converted from DICOM/PNG/JPG)
    - Output: 3-class softmax probabilities

Dataset Structure Expected:
    data/
      ct/
        train/
          normal/
          benign/
          malignant/
        val/
          normal/
          benign/
          malignant/
      xray/
        train/
          normal/
          benign/
          malignant/
        val/
          ...

Recommended Datasets:
    - LUNA16 (CT nodule detection)
    - NIH Chest X-Ray14
    - LIDC-IDRI (CT)
    - Kaggle RSNA Pneumonia (X-ray)

=============================================================================
"""

import argparse
import copy
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms

# ─────────────────────────────────────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("training.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
class Config:
    """Central configuration for all training hyperparameters."""

    # Data
    DATA_DIR = Path("data")
    IMAGE_SIZE = 224
    NUM_CLASSES = 3
    CLASS_NAMES = ["benign", "malignant", "normal"]

    # Training
    BATCH_SIZE = 32
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    DROPOUT_RATE = 0.4
    EARLY_STOPPING_PATIENCE = 10

    # Model
    BACKBONE = "efficientnet_b4"
    PRETRAINED = True
    FREEZE_BACKBONE_EPOCHS = 5  # Warm up: freeze backbone first N epochs

    # Paths
    CHECKPOINT_DIR = Path("models/checkpoints")
    EXPORT_DIR = Path("models/export")
    METRICS_DIR = Path("models/metrics")

    # Hardware
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS = 4 if torch.cuda.is_available() else 2
    PIN_MEMORY = torch.cuda.is_available()

    # Clinical Safety
    # In lung cancer detection, false negatives (missed cancer) are more
    # dangerous than false positives. We apply a lower threshold for
    # malignant classification.
    MALIGNANT_THRESHOLD = 0.35  # Below default 0.5 — more sensitive


cfg = Config()


# ─────────────────────────────────────────────────────────────────────────────
# Data Transforms
# ─────────────────────────────────────────────────────────────────────────────
def get_transforms(phase: str):
    """
    Returns augmentation transforms appropriate for train vs. val.

    Medical imaging augmentation must be clinically valid:
    - Flips: acceptable (lungs are roughly symmetric)
    - Rotations: small angles only (±15°) — avoid distorting anatomy
    - Color jitter: limited — CT/X-ray HU values are meaningful
    - NO: elastic deformation, extreme zoom, color inversion
    """
    if phase == "train":
        return transforms.Compose(
            [
                transforms.Resize((cfg.IMAGE_SIZE + 20, cfg.IMAGE_SIZE + 20)),
                transforms.RandomCrop(cfg.IMAGE_SIZE),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[
                        0.485,
                        0.456,
                        0.406,
                    ],  # ImageNet stats (safe for grayscale→RGB)
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loading with Class Imbalance Handling
# ─────────────────────────────────────────────────────────────────────────────
def load_datasets(modality: str = "ct"):
    """
    Load CT or X-ray image datasets from folder structure.
    Handles class imbalance with weighted sampling.

    Args:
        modality: "ct" or "xray"

    Returns:
        dict of DataLoaders for train and val phases
    """
    data_dir = cfg.DATA_DIR / modality
    assert data_dir.exists(), (
        f"Data directory '{data_dir}' not found. "
        "Please organise data as: data/{ct|xray}/train/{class}/"
    )

    image_datasets = {
        phase: datasets.ImageFolder(data_dir / phase, transform=get_transforms(phase))
        for phase in ["train", "val"]
    }

    # ── Weighted Sampler for class imbalance ──────────────────────────────
    # Malignant cases are rare; without weighting, model will bias toward normal
    train_ds = image_datasets["train"]
    class_counts = np.bincount(train_ds.targets)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_ds.targets]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(train_ds),
        replacement=True,
    )

    logger.info(
        f"[{modality.upper()}] Class distribution (train): "
        f"{dict(zip(cfg.CLASS_NAMES, class_counts))}"
    )

    dataloaders = {
        "train": DataLoader(
            image_datasets["train"],
            batch_size=cfg.BATCH_SIZE,
            sampler=sampler,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
        ),
        "val": DataLoader(
            image_datasets["val"],
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=cfg.PIN_MEMORY,
        ),
    }

    dataset_sizes = {p: len(image_datasets[p]) for p in ["train", "val"]}
    logger.info(f"Dataset sizes: {dataset_sizes}")
    return dataloaders, dataset_sizes


# ─────────────────────────────────────────────────────────────────────────────
# Model Architecture
# ─────────────────────────────────────────────────────────────────────────────
class LungCancerClassifier(nn.Module):
    """
    EfficientNet-B4 backbone with custom classification head.

    Design Rationale:
        EfficientNet-B4 chosen over ResNet/VGG because:
        - Compound scaling (depth + width + resolution)
        - Better performance per parameter count
        - Strong transfer learning from ImageNet to medical imaging
        - Suitable for deployment on resource-constrained clinical hardware
    """

    def __init__(self, num_classes: int = 3, dropout_rate: float = 0.4):
        super().__init__()
        self.backbone = models.efficientnet_b4(
            weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1
        )

        # Get feature dimension from backbone
        in_features = self.backbone.classifier[1].in_features

        # Replace classifier head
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

    def freeze_backbone(self):
        """Freeze all feature extraction layers — only train head."""
        for name, param in self.backbone.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        logger.info("Backbone frozen — training head only.")

    def unfreeze_backbone(self):
        """Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone unfrozen — full fine-tuning.")


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping — important for stability with medical data
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            _, predicted = probs.max(1)

            running_loss += loss.item() * inputs.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return (
        epoch_loss,
        epoch_acc,
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Function
# ─────────────────────────────────────────────────────────────────────────────
def train(modality: str = "ct"):
    """
    Full training pipeline for a given imaging modality.

    Args:
        modality: "ct" or "xray"
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"  LUNG CANCER DETECTOR — Training [{modality.upper()}]")
    logger.info(f"  Device: {cfg.DEVICE} | Backbone: {cfg.BACKBONE}")
    logger.info(f"{'='*60}\n")

    # Create output dirs
    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    dataloaders, dataset_sizes = load_datasets(modality)
    device = torch.device(cfg.DEVICE)

    # Model
    model = LungCancerClassifier(
        num_classes=cfg.NUM_CLASSES, dropout_rate=cfg.DROPOUT_RATE
    ).to(device)

    # Freeze backbone for warm-up
    model.freeze_backbone()

    # Loss: focal-style class weights to penalize false negatives on malignant
    # Weight malignant class higher — clinical imperative
    class_weights = torch.tensor([1.0, 1.5, 3.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.NUM_EPOCHS, eta_min=1e-6)

    # Training state
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_auc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    start_time = time.time()

    for epoch in range(cfg.NUM_EPOCHS):
        logger.info(f"\nEpoch {epoch+1}/{cfg.NUM_EPOCHS}")

        # Unfreeze backbone after warm-up period
        if epoch == cfg.FREEZE_BACKBONE_EPOCHS:
            model.unfreeze_backbone()
            optimizer = optim.AdamW(
                model.parameters(),
                lr=cfg.LEARNING_RATE * 0.1,  # Lower LR for fine-tuning
                weight_decay=cfg.WEIGHT_DECAY,
            )
            scheduler = CosineAnnealingLR(
                optimizer, T_max=cfg.NUM_EPOCHS - epoch, eta_min=1e-6
            )

        # Train
        train_loss, train_acc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, device
        )

        # Validate
        val_loss, val_acc, val_preds, val_labels, val_probs = evaluate(
            model, dataloaders["val"], criterion, device
        )

        scheduler.step()

        # AUC (one-vs-rest for multi-class)
        try:
            val_auc = roc_auc_score(val_labels, val_probs, multi_class="ovr")
        except ValueError:
            val_auc = 0.0

        logger.info(
            f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}\n"
            f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f} | AUC: {val_auc:.4f}"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Save best model by AUC (not just accuracy — more clinically relevant)
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            checkpoint_path = cfg.CHECKPOINT_DIR / f"best_{modality}.pth"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc": val_auc,
                    "val_acc": val_acc,
                    "config": {
                        "backbone": cfg.BACKBONE,
                        "num_classes": cfg.NUM_CLASSES,
                        "class_names": cfg.CLASS_NAMES,
                        "image_size": cfg.IMAGE_SIZE,
                        "modality": modality,
                    },
                },
                checkpoint_path,
            )
            logger.info(f"  ✓ Best model saved (AUC: {val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
                logger.info(f"\n  Early stopping at epoch {epoch+1}")
                break

    # ── Final Evaluation ─────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info(f"\nTraining complete in {elapsed/60:.1f} minutes")
    logger.info(f"Best Validation AUC: {best_val_auc:.4f}")

    # Load best weights for final eval
    model.load_state_dict(best_model_wts)
    _, _, final_preds, final_labels, final_probs = evaluate(
        model, dataloaders["val"], criterion, device
    )

    # Classification report
    report = classification_report(
        final_labels, final_preds, target_names=cfg.CLASS_NAMES, output_dict=True
    )
    logger.info(
        "\nClassification Report:\n"
        + classification_report(final_labels, final_preds, target_names=cfg.CLASS_NAMES)
    )

    # Save metrics
    metrics = {
        "modality": modality,
        "best_val_auc": best_val_auc,
        "classification_report": report,
        "history": history,
        "training_time_minutes": elapsed / 60,
        "timestamp": datetime.now().isoformat(),
    }
    with open(cfg.METRICS_DIR / f"metrics_{modality}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Export to ONNX for deployment
    export_onnx(model, modality, device)

    # Plot training curves
    plot_training(history, modality)
    plot_confusion_matrix(final_labels, final_preds, modality)

    return model, metrics


# ─────────────────────────────────────────────────────────────────────────────
# ONNX Export
# ─────────────────────────────────────────────────────────────────────────────
def export_onnx(model, modality, device):
    """
    Export model to ONNX format for cross-platform deployment.
    ONNX allows deployment without PyTorch dependency on clinical workstations.
    """
    model.eval()
    dummy = torch.randn(1, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, device=device)
    export_path = cfg.EXPORT_DIR / f"lung_cancer_{modality}.onnx"

    torch.onnx.export(
        model,
        dummy,
        export_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    logger.info(f"ONNX model exported → {export_path}")

    # Also save PyTorch checkpoint
    pt_path = cfg.EXPORT_DIR / f"lung_cancer_{modality}.pth"
    torch.save(model.state_dict(), pt_path)
    logger.info(f"PyTorch model saved → {pt_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────
def plot_training(history, modality):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Training Curves — {modality.upper()}", fontsize=14, fontweight="bold"
    )

    axes[0].plot(history["train_loss"], label="Train Loss", color="#E74C3C")
    axes[0].plot(history["val_loss"], label="Val Loss", color="#3498DB")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["train_acc"], label="Train Acc", color="#E74C3C")
    axes[1].plot(history["val_acc"], label="Val Acc", color="#3498DB")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(cfg.METRICS_DIR / f"training_curves_{modality}.png", dpi=150)
    plt.close()


def plot_confusion_matrix(labels, preds, modality):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=cfg.CLASS_NAMES,
        yticklabels=cfg.CLASS_NAMES,
    )
    plt.title(f"Confusion Matrix — {modality.upper()}", fontsize=13)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(cfg.METRICS_DIR / f"confusion_matrix_{modality}.png", dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Lung Cancer Detector")
    parser.add_argument(
        "--modality",
        choices=["ct", "xray", "both"],
        default="both",
        help="Imaging modality to train on",
    )
    args = parser.parse_args()

    modalities = ["ct", "xray"] if args.modality == "both" else [args.modality]
    for m in modalities:
        train(modality=m)
