from pathlib import Path
from collections import Counter

from torchvision.datasets import ImageFolder
from torch.utils.data import WeightedRandomSampler


DATASET_ROOT = Path("data_clean/ct/train")


def create_balanced_sampler(dataset):
    """
    Creates a WeightedRandomSampler so minority classes
    are sampled more frequently during training.
    """

    class_counts = Counter(dataset.targets)

    print("\nClass distribution:")
    for class_idx, count in sorted(class_counts.items()):
        class_name = dataset.classes[class_idx]
        print(f"  {class_name}: {count}")

    # Weight = inverse class frequency
    class_weights = {
        class_idx: 1.0 / count
        for class_idx, count in class_counts.items()
    }

    sample_weights = [
        class_weights[class_idx]
        for class_idx in dataset.targets
    ]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(dataset),
        replacement=True
    )

    print("\nSampling weights:")
    for class_idx, weight in sorted(class_weights.items()):
        print(
            f"  {dataset.classes[class_idx]}: "
            f"{weight:.6f}"
        )

    return sampler


if __name__ == "__main__":

    dataset = ImageFolder(DATASET_ROOT)

    print("=" * 60)
    print("LungCare Balanced Dataset Loader")
    print("=" * 60)

    print(f"\nDataset: {DATASET_ROOT}")
    print(f"Total images: {len(dataset)}")
    print(f"Classes: {dataset.classes}")

    sampler = create_balanced_sampler(dataset)

    print("\nBalanced sampler created successfully.")