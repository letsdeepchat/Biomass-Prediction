"""
Test Time Augmentation (TTA) for improved inference.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Callable, Any
from utils import get_image_transforms
import albumentations as A


class TestTimeAugmentation:
    """Test Time Augmentation for robust inference."""

    def __init__(self, base_transforms: List[Callable] = None):
        """Initialize TTA with augmentation strategies."""
        if base_transforms is None:
            self.augmentations = self._get_default_augmentations()
        else:
            self.augmentations = base_transforms

    def _get_default_augmentations(self) -> List[Callable]:
        """Get default augmentation strategies."""
        return [
            # Original image
            lambda x: x,

            # Horizontal flip
            lambda x: A.Compose([A.HorizontalFlip(p=1.0)])(image=x)['image'],

            # Vertical flip
            lambda x: A.Compose([A.VerticalFlip(p=1.0)])(image=x)['image'],

            # Horizontal + Vertical flip
            lambda x: A.Compose([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)])(image=x)['image'],

            # Slight rotation
            lambda x: A.Compose([A.Rotate(limit=10, p=1.0)])(image=x)['image'],

            # Brightness adjustment
            lambda x: A.Compose([A.RandomBrightnessContrast(brightness_limit=0.1, p=1.0)])(image=x)['image'],

            # Contrast adjustment
            lambda x: A.Compose([A.RandomBrightnessContrast(contrast_limit=0.1, p=1.0)])(image=x)['image'],
        ]

    def apply_tta(self, model: torch.nn.Module, image: torch.Tensor,
                  tabular_data: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply TTA to get robust predictions.

        Args:
            model: PyTorch model
            image: Input image tensor [C, H, W]
            tabular_data: Tabular features [F]
            device: Target device

        Returns:
            Tuple of (mean_prediction, uncertainty)
        """
        model.eval()
        predictions = []

        # Convert to numpy for augmentations
        image_np = image.permute(1, 2, 0).cpu().numpy()

        with torch.no_grad():
            for aug_func in self.augmentations:
                try:
                    # Apply augmentation
                    aug_image_np = aug_func(image_np)

                    # Convert back to tensor
                    if isinstance(aug_image_np, np.ndarray):
                        aug_image = torch.from_numpy(aug_image_np).permute(2, 0, 1).float()
                    else:
                        aug_image = aug_image_np

                    # Ensure proper shape and move to device
                    aug_image = aug_image.unsqueeze(0).to(device)  # Add batch dimension
                    tabular_batch = tabular_data.unsqueeze(0).to(device)

                    # Get prediction
                    if hasattr(model, 'predict_with_uncertainty'):
                        pred, _ = model.predict_with_uncertainty(aug_image, tabular_batch, num_samples=1)
                    else:
                        pred = model(aug_image, tabular_batch)
                        if isinstance(pred, tuple):  # Handle uncertainty models
                            pred = pred[0]

                    predictions.append(pred.squeeze(0).cpu())

                except Exception as e:
                    print(f"TTA augmentation failed: {e}")
                    continue

        if not predictions:
            # Fallback to original prediction
            image_batch = image.unsqueeze(0).to(device)
            tabular_batch = tabular_data.unsqueeze(0).to(device)

            with torch.no_grad():
                if hasattr(model, 'predict_with_uncertainty'):
                    pred, _ = model.predict_with_uncertainty(image_batch, tabular_batch, num_samples=1)
                else:
                    pred = model(image_batch, tabular_batch)
                    if isinstance(pred, tuple):
                        pred = pred[0]

            predictions = [pred.squeeze(0).cpu()]

        # Aggregate predictions
        predictions_tensor = torch.stack(predictions)
        mean_prediction = predictions_tensor.mean(dim=0)
        uncertainty = predictions_tensor.std(dim=0)

        return mean_prediction, uncertainty

    def apply_tta_batch(self, model: torch.nn.Module, images: torch.Tensor,
                       tabular_data: torch.Tensor, device: torch.device,
                       batch_size: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply TTA to a batch of samples.

        Args:
            model: PyTorch model
            images: Batch of images [B, C, H, W]
            tabular_data: Batch of tabular features [B, F]
            device: Target device
            batch_size: Batch size for processing

        Returns:
            Tuple of (mean_predictions, uncertainties)
        """
        all_predictions = []
        all_uncertainties = []

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_tabular = tabular_data[i:i+batch_size]

            batch_preds = []
            batch_uncerts = []

            for j in range(len(batch_images)):
                pred, uncert = self.apply_tta(model, batch_images[j], batch_tabular[j], device)
                batch_preds.append(pred)
                batch_uncerts.append(uncert)

            all_predictions.extend(batch_preds)
            all_uncertainties.extend(batch_uncerts)

        return torch.stack(all_predictions), torch.stack(all_uncertainties)


def create_light_tta() -> TestTimeAugmentation:
    """Create light TTA with minimal augmentations."""
    light_augs = [
        lambda x: x,  # Original
        lambda x: A.Compose([A.HorizontalFlip(p=1.0)])(image=x)['image'],  # Horizontal flip
    ]
    return TestTimeAugmentation(light_augs)


def create_heavy_tta() -> TestTimeAugmentation:
    """Create heavy TTA with extensive augmentations."""
    heavy_augs = [
        lambda x: x,  # Original
        lambda x: A.Compose([A.HorizontalFlip(p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.VerticalFlip(p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.HorizontalFlip(p=1.0), A.VerticalFlip(p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.Rotate(limit=5, p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.Rotate(limit=-5, p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.RandomBrightnessContrast(brightness_limit=0.05, p=1.0)])(image=x)['image'],
        lambda x: A.Compose([A.GaussianBlur(blur_limit=3, p=1.0)])(image=x)['image'],
    ]
    return TestTimeAugmentation(heavy_augs)


class TTAInferencePipeline:
    """Complete inference pipeline with TTA support."""

    def __init__(self, model: torch.nn.Module, tta_strategy: str = "light"):
        self.model = model
        self.device = next(model.parameters()).device

        if tta_strategy == "light":
            self.tta = create_light_tta()
        elif tta_strategy == "heavy":
            self.tta = create_heavy_tta()
        else:
            self.tta = TestTimeAugmentation()

    def predict(self, images: torch.Tensor, tabular_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make predictions with TTA."""
        return self.tta.apply_tta_batch(self.model, images, tabular_data, self.device)

    def predict_single(self, image: torch.Tensor, tabular_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Make prediction for single sample with TTA."""
        return self.tta.apply_tta(self.model, image, tabular_data, self.device)


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create dummy model and data
    from advanced_model import AdvancedBiomassModel

    model = AdvancedBiomassModel(num_tabular_features=4, num_targets=5)
    model = model.to(device)

    # Create TTA pipeline
    tta_pipeline = TTAInferencePipeline(model, tta_strategy="light")

    # Dummy data
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224)
    tabular = torch.randn(batch_size, 4)

    # Make predictions with TTA
    predictions, uncertainties = tta_pipeline.predict(images, tabular)

    print(f"TTA Predictions shape: {predictions.shape}")
    print(f"TTA Uncertainties shape: {uncertainties.shape}")
    print(f"Sample prediction: {predictions[0]}")
    print(f"Sample uncertainty: {uncertainties[0]}")