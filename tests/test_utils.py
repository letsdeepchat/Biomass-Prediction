"""
Unit tests for utility functions.
"""

import pytest
import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

from utils import (
    set_seed, get_image_transforms, load_image, prepare_tabular_features,
    calculate_weighted_r2, get_target_weights, save_checkpoint, load_checkpoint
)
from config import *


class TestSeedSetting:
    """Test seed setting functionality."""

    def test_set_seed_reproducibility(self):
        """Test that setting seed produces reproducible results."""
        set_seed(42)
        tensor1 = torch.randn(10)

        set_seed(42)
        tensor2 = torch.randn(10)

        assert torch.equal(tensor1, tensor2)

    def test_numpy_seed(self):
        """Test numpy random seed."""
        set_seed(42)
        array1 = np.random.randn(10)

        set_seed(42)
        array2 = np.random.randn(10)

        np.testing.assert_array_equal(array1, array2)


class TestImageTransforms:
    """Test image transformation functions."""

    def test_get_image_transforms_train(self):
        """Test training transforms."""
        transforms = get_image_transforms(train=True)
        assert transforms is not None

        # Test with dummy image
        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = transforms(image=dummy_image)
        assert 'image' in result

    def test_get_image_transforms_val(self):
        """Test validation transforms."""
        transforms = get_image_transforms(train=False)
        assert transforms is not None

        dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = transforms(image=dummy_image)
        assert 'image' in result


class TestImageLoading:
    """Test image loading functionality."""

    def test_load_image_success(self):
        """Test successful image loading."""
        # Create a dummy image file for testing
        import tempfile
        import cv2

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            # Create a dummy image
            dummy_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            cv2.imwrite(tmp.name, dummy_img)

            # Test loading
            loaded_img = load_image(tmp.name)
            assert loaded_img.shape == (100, 100, 3)
            assert loaded_img.dtype == np.uint8

            # Clean up
            import os
            os.unlink(tmp.name)

    def test_load_image_failure(self):
        """Test image loading failure handling."""
        # Test with non-existent file
        loaded_img = load_image("non_existent_file.jpg")
        assert loaded_img.shape == (224, 224, 3)  # Should return blank image
        assert loaded_img.dtype == np.uint8


class TestTabularPreprocessing:
    """Test tabular data preprocessing."""

    @pytest.fixture
    def sample_df(self):
        """Create sample dataframe for testing."""
        return pd.DataFrame({
            'feature1': [1.0, 2.0, 3.0, 4.0, 5.0],
            'feature2': [10.0, 20.0, 30.0, 40.0, 50.0],
            'category': ['A', 'B', 'A', 'B', 'A']
        })

    def test_prepare_tabular_features_fit(self, sample_df):
        """Test tabular feature preparation with fitting."""
        result_df, scaler, encoders = prepare_tabular_features(
            sample_df, ['category'], ['feature1', 'feature2'], fit_scaler=True
        )

        assert scaler is not None
        assert 'category' in encoders
        assert result_df.shape == sample_df.shape

    def test_prepare_tabular_features_transform(self, sample_df):
        """Test tabular feature preparation with transformation only."""
        # First fit
        _, scaler, encoders = prepare_tabular_features(
            sample_df, ['category'], ['feature1', 'feature2'], fit_scaler=True
        )

        # Then transform
        result_df, _, _ = prepare_tabular_features(
            sample_df, ['category'], ['feature1', 'feature2'],
            fit_scaler=False, scaler=scaler, encoders=encoders
        )

        assert result_df.shape == sample_df.shape


class TestMetrics:
    """Test metric calculation functions."""

    def test_calculate_weighted_r2(self):
        """Test weighted R² calculation."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
        weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

        r2 = calculate_weighted_r2(y_true, y_pred, weights)
        assert isinstance(r2, float)
        assert r2 >= -1.0 and r2 <= 1.0

    def test_get_target_weights(self):
        """Test target weight retrieval."""
        for target in TARGET_COLS:
            weight = get_target_weights(target)
            assert isinstance(weight, float)
            assert weight > 0

    def test_get_target_weights_unknown(self):
        """Test unknown target weight."""
        weight = get_target_weights("unknown_target")
        assert weight == 1.0


class TestCheckpointing:
    """Test model checkpointing functionality."""

    @pytest.fixture
    def dummy_model(self):
        """Create a dummy model for testing."""
        return torch.nn.Linear(10, 5)

    @pytest.fixture
    def dummy_optimizer(self, dummy_model):
        """Create a dummy optimizer."""
        return torch.optim.Adam(dummy_model.parameters())

    def test_save_checkpoint(self, dummy_model, dummy_optimizer, tmp_path):
        """Test checkpoint saving."""
        checkpoint_path = tmp_path / "test_checkpoint.pth"

        save_checkpoint(dummy_model, dummy_optimizer, epoch=5, loss=0.5,
                       filename=str(checkpoint_path))

        assert checkpoint_path.exists()

    def test_load_checkpoint(self, dummy_model, dummy_optimizer, tmp_path):
        """Test checkpoint loading."""
        checkpoint_path = tmp_path / "test_checkpoint.pth"

        # Save first
        save_checkpoint(dummy_model, dummy_optimizer, epoch=5, loss=0.5,
                       filename=str(checkpoint_path))

        # Create new model and optimizer
        new_model = torch.nn.Linear(10, 5)
        new_optimizer = torch.optim.Adam(new_model.parameters())

        # Load checkpoint
        loaded_model, loaded_optimizer, epoch, loss = load_checkpoint(
            new_model, new_optimizer, str(checkpoint_path)
        )

        assert epoch == 5
        assert loss == 0.5
        assert isinstance(loaded_model, torch.nn.Module)
        assert isinstance(loaded_optimizer, torch.optim.Optimizer)


class TestIntegration:
    """Integration tests for utility functions."""

    def test_full_preprocessing_pipeline(self, sample_df):
        """Test complete preprocessing pipeline."""
        # Add target columns for testing
        sample_df = sample_df.copy()
        for target in TARGET_COLS:
            sample_df[target] = np.random.randn(len(sample_df))

        # Test preprocessing
        processed_df, scaler, encoders = prepare_tabular_features(
            sample_df, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
        )

        assert processed_df is not None
        assert scaler is not None
        assert encoders is not None

    def test_seed_consistency_across_functions(self):
        """Test that seed setting affects all random operations consistently."""
        set_seed(123)

        # Test torch
        tensor1 = torch.randn(5)
        array1 = np.random.randn(5)

        set_seed(123)

        # Test torch again
        tensor2 = torch.randn(5)
        array2 = np.random.randn(5)

        assert torch.equal(tensor1, tensor2)
        np.testing.assert_array_equal(array1, array2)


if __name__ == "__main__":
    pytest.main([__file__])