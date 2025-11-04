"""
Advanced data augmentation strategies for biomass prediction.
"""

import numpy as np
import cv2
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import List, Dict, Any, Optional, Callable
import random


class AdvancedAugmentationPipeline:
    """Advanced augmentation pipeline with domain-specific transforms."""

    def __init__(self, is_training: bool = True, severity: str = "medium"):
        """
        Initialize advanced augmentation pipeline.

        Args:
            is_training: Whether this is for training data
            severity: Augmentation severity ('light', 'medium', 'heavy')
        """
        self.is_training = is_training
        self.severity = severity
        self.augmentations = self._build_augmentation_pipeline()

    def _build_augmentation_pipeline(self) -> A.Compose:
        """Build the augmentation pipeline based on severity."""

        if not self.is_training:
            return A.Compose([
                A.Resize(224, 224),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

        # Base transforms
        transforms = [A.Resize(224, 224)]

        if self.severity == "light":
            transforms.extend([
                A.HorizontalFlip(p=0.3),
                A.VerticalFlip(p=0.2),
                A.Rotate(limit=15, p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.2),
            ])

        elif self.severity == "medium":
            transforms.extend([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.Rotate(limit=30, p=0.4),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.1),
                A.GaussNoise(var_limit=(10, 50), p=0.1),
                A.RandomResizedCrop(224, 224, scale=(0.8, 1.0), p=0.2),
            ])

        elif self.severity == "heavy":
            transforms.extend([
                A.HorizontalFlip(p=0.6),
                A.VerticalFlip(p=0.4),
                A.Rotate(limit=45, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
                A.GaussianBlur(blur_limit=5, p=0.2),
                A.GaussNoise(var_limit=(20, 80), p=0.2),
                A.RandomResizedCrop(224, 224, scale=(0.7, 1.0), p=0.3),
                A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.1),
                A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.1),
                A.OpticalDistortion(distort_limit=0.05, shift_limit=0.05, p=0.1),
            ])

        # Domain-specific augmentations for biomass/agricultural images
        transforms.extend(self._get_domain_specific_augmentations())

        # Final normalization and tensor conversion
        transforms.extend([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        return A.Compose(transforms)

    def _get_domain_specific_augmentations(self) -> List[A.BasicTransform]:
        """Get domain-specific augmentations for biomass prediction."""

        domain_transforms = []

        if self.severity in ["medium", "heavy"]:
            # Simulate different lighting conditions (important for field images)
            domain_transforms.extend([
                A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1,
                             num_shadows_upper=2, shadow_dimension=5, p=0.1),
                A.RandomSunFlare(flare_roi=(0, 0, 0.3, 0.3), angle_lower=0, angle_upper=1,
                               num_flare_circles_lower=1, num_flare_circles_upper=2,
                               src_radius=50, src_color=(255, 255, 255), p=0.05),
            ])

        if self.severity == "heavy":
            # Simulate weather conditions that affect biomass measurement
            domain_transforms.extend([
                A.RandomFog(fog_coef_lower=0.01, fog_coef_upper=0.1, p=0.05),
                A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=5,
                           drop_width=1, drop_color=(200, 200, 200),
                           blur_value=1, brightness_coefficient=0.7, p=0.03),
            ])

        return domain_transforms

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Apply augmentations to an image."""
        augmented = self.augmentations(image=image)
        return augmented['image']


class AdaptiveAugmentation:
    """Adaptive augmentation that adjusts based on training progress."""

    def __init__(self, base_pipeline: AdvancedAugmentationPipeline):
        self.base_pipeline = base_pipeline
        self.epoch = 0
        self.total_epochs = 50

    def set_epoch(self, epoch: int, total_epochs: int):
        """Update epoch for adaptive augmentation."""
        self.epoch = epoch
        self.total_epochs = total_epochs

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Apply adaptive augmentations."""
        # Increase augmentation severity as training progresses
        progress = self.epoch / self.total_epochs

        if progress < 0.3:
            # Early training: lighter augmentations
            severity = "light"
        elif progress < 0.7:
            # Mid training: medium augmentations
            severity = "medium"
        else:
            # Late training: heavier augmentations for robustness
            severity = "heavy"

        # Create pipeline with current severity
        adaptive_pipeline = AdvancedAugmentationPipeline(
            is_training=True, severity=severity
        )

        return adaptive_pipeline(image)


class CutMixAugmentation:
    """CutMix augmentation for better regularization."""

    def __init__(self, alpha: float = 1.0, p: float = 0.5):
        self.alpha = alpha
        self.p = p

    def __call__(self, batch_images: torch.Tensor, batch_targets: torch.Tensor) -> tuple:
        """Apply CutMix to a batch."""
        if random.random() > self.p:
            return batch_images, batch_targets

        batch_size = batch_images.size(0)

        # Randomly sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)

        # Get random index for mixing
        rand_index = torch.randperm(batch_size)

        # Create mixed images
        bbx1, bby1, bbx2, bby2 = self._rand_bbox(batch_images.size(), lam)
        batch_images[:, :, bbx1:bbx2, bby1:bby2] = batch_images[rand_index, :, bbx1:bbx2, bby1:bby2]

        # Adjust lambda to match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (batch_images.size()[-1] * batch_images.size()[-2]))

        # Mix targets
        mixed_targets = lam * batch_targets + (1 - lam) * batch_targets[rand_index]

        return batch_images, mixed_targets

    def _rand_bbox(self, size: torch.Size, lam: float) -> tuple:
        """Generate random bounding box for CutMix."""
        W = size[3]
        H = size[2]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # Uniform
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2


class MixUpAugmentation:
    """MixUp augmentation for better generalization."""

    def __init__(self, alpha: float = 0.2, p: float = 0.5):
        self.alpha = alpha
        self.p = p

    def __call__(self, batch_images: torch.Tensor, batch_targets: torch.Tensor) -> tuple:
        """Apply MixUp to a batch."""
        if random.random() > self.p:
            return batch_images, batch_targets

        batch_size = batch_images.size(0)

        # Sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)

        # Get random permutation
        rand_index = torch.randperm(batch_size)

        # Mix images and targets
        mixed_images = lam * batch_images + (1 - lam) * batch_images[rand_index]
        mixed_targets = lam * batch_targets + (1 - lam) * batch_targets[rand_index]

        return mixed_images, mixed_targets


class EnsembleAugmentation:
    """Ensemble of multiple augmentation strategies."""

    def __init__(self, augmentations: List[Callable], weights: Optional[List[float]] = None):
        self.augmentations = augmentations
        self.weights = weights or [1.0 / len(augmentations)] * len(augmentations)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """Randomly select and apply an augmentation."""
        aug_idx = random.choices(range(len(self.augmentations)), weights=self.weights)[0]
        return self.augmentations[aug_idx](image)


def create_comprehensive_augmentation_pipeline(severity: str = "medium",
                                             use_adaptive: bool = False,
                                             use_cutmix: bool = False,
                                             use_mixup: bool = False) -> Dict[str, Any]:
    """
    Create a comprehensive augmentation pipeline.

    Args:
        severity: Augmentation severity ('light', 'medium', 'heavy')
        use_adaptive: Whether to use adaptive augmentation
        use_cutmix: Whether to include CutMix
        use_mixup: Whether to include MixUp

    Returns:
        Dictionary containing augmentation components
    """

    # Base augmentation pipeline
    base_aug = AdvancedAugmentationPipeline(is_training=True, severity=severity)

    # Adaptive augmentation
    adaptive_aug = None
    if use_adaptive:
        adaptive_aug = AdaptiveAugmentation(base_aug)

    # Batch-level augmentations
    cutmix_aug = None
    mixup_aug = None

    if use_cutmix:
        cutmix_aug = CutMixAugmentation(alpha=1.0, p=0.5)

    if use_mixup:
        mixup_aug = MixUpAugmentation(alpha=0.2, p=0.5)

    # Validation augmentation (always light)
    val_aug = AdvancedAugmentationPipeline(is_training=False, severity="light")

    return {
        'train_base': base_aug,
        'train_adaptive': adaptive_aug,
        'cutmix': cutmix_aug,
        'mixup': mixup_aug,
        'validation': val_aug
    }


def apply_batch_augmentations(images: torch.Tensor, targets: torch.Tensor,
                            augmentations: Dict[str, Any]) -> tuple:
    """Apply batch-level augmentations to a training batch."""

    # Apply CutMix if available
    if augmentations.get('cutmix') is not None:
        images, targets = augmentations['cutmix'](images, targets)

    # Apply MixUp if available (usually mutually exclusive with CutMix)
    elif augmentations.get('mixup') is not None:
        images, targets = augmentations['mixup'](images, targets)

    return images, targets


if __name__ == "__main__":
    # Example usage
    import matplotlib.pyplot as plt

    # Create augmentation pipeline
    aug_pipeline = create_comprehensive_augmentation_pipeline(
        severity="medium",
        use_adaptive=True,
        use_cutmix=True,
        use_mixup=False
    )

    # Test with dummy image
    dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # Apply base augmentation
    augmented = aug_pipeline['train_base'](dummy_image)
    print(f"Base augmentation output shape: {augmented.shape}")

    # Test adaptive augmentation
    if aug_pipeline['train_adaptive']:
        aug_pipeline['train_adaptive'].set_epoch(25, 50)  # Mid-training
        adaptive_augmented = aug_pipeline['train_adaptive'](dummy_image)
        print(f"Adaptive augmentation output shape: {adaptive_augmented.shape}")

    print("Advanced augmentation pipeline created successfully!")