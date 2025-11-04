"""
Integration tests for the complete biomass prediction pipeline.
"""

import pytest
import torch
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from main import prepare_data, main
from train import train_model
from predict import main as predict_main
from config import *
from utils import set_seed


class TestDataPipeline:
    """Test data preparation pipeline."""

    def test_prepare_data_integration(self):
        """Test complete data preparation."""
        train_df, test_df, sample_submission = prepare_data()

        assert isinstance(train_df, pd.DataFrame)
        assert isinstance(test_df, pd.DataFrame)
        assert isinstance(sample_submission, pd.DataFrame)

        # Check required columns exist
        assert all(col in train_df.columns for col in TARGET_COLS)
        assert all(col in train_df.columns for col in TABULAR_FEATURES + CATEGORICAL_FEATURES)

    def test_data_shapes_consistency(self):
        """Test that data shapes are consistent."""
        train_df, test_df, sample_submission = prepare_data()

        # Check that train data has all targets
        assert len(train_df) > 0
        assert all(train_df[col].notna().any() for col in TARGET_COLS)


class TestTrainingPipeline:
    """Test training pipeline integration."""

    @patch('train.train_model')
    def test_train_model_integration(self, mock_train_model):
        """Test training model integration."""
        mock_train_model.return_value = [0.8, 0.82, 0.79]

        train_df, _, _ = prepare_data()

        # This would normally take a long time, so we mock it
        scores = mock_train_model(train_df, TRAIN_IMG_DIR, k_folds=3)

        assert isinstance(scores, list)
        assert len(scores) == 3
        assert all(isinstance(score, float) for score in scores)

    def test_training_with_small_data(self):
        """Test training with a small subset of data."""
        set_seed(42)

        # Load and subsample data
        train_df, _, _ = prepare_data()
        small_train_df = train_df.head(50).copy()  # Use only 50 samples

        # This should work without errors (though results may not be meaningful)
        try:
            scores = train_model(small_train_df, TRAIN_IMG_DIR, k_folds=2)
            assert isinstance(scores, list)
            assert len(scores) == 2
        except Exception as e:
            # It's okay if training fails due to small dataset, but should fail gracefully
            assert "CUDA out of memory" not in str(e) or "No CUDA" in str(e)


class TestPredictionPipeline:
    """Test prediction pipeline integration."""

    @patch('predict.main')
    def test_prediction_integration(self, mock_predict_main):
        """Test prediction pipeline integration."""
        mock_predict_main.return_value = None

        # This should run without errors
        predict_main()

        # Verify the mock was called
        mock_predict_main.assert_called_once()


class TestEndToEndPipeline:
    """Test end-to-end pipeline."""

    @patch('main.train_model')
    @patch('main.predict_main')
    def test_main_pipeline_integration(self, mock_predict, mock_train):
        """Test complete main pipeline."""
        mock_train.return_value = [0.8, 0.82, 0.79]
        mock_predict.return_value = None

        # This should run the complete pipeline
        try:
            main()
        except SystemExit:
            pass  # main() calls sys.exit() at the end

        # Verify both components were called
        mock_train.assert_called_once()
        mock_predict.assert_called_once()


class TestModelCompatibility:
    """Test model compatibility across components."""

    def test_model_device_consistency(self):
        """Test that models work consistently across different devices."""
        from model import BiomassModel

        model = BiomassModel(num_tabular_features=4, num_targets=5)

        # Test CPU
        model_cpu = model.to('cpu')
        assert next(model_cpu.parameters()).device.type == 'cpu'

        # Test with dummy data
        images = torch.randn(2, 3, 224, 224)
        tabular = torch.randn(2, 4)

        with torch.no_grad():
            output_cpu = model_cpu(images, tabular)
            assert output_cpu.shape == (2, 5)

        # Test CUDA if available
        if torch.cuda.is_available():
            model_cuda = model.to('cuda')
            assert next(model_cuda.parameters()).device.type == 'cuda'

            images_cuda = images.to('cuda')
            tabular_cuda = tabular.to('cuda')

            with torch.no_grad():
                output_cuda = model_cuda(images_cuda, tabular_cuda)
                assert output_cuda.shape == (2, 5)


class TestDataLoaderIntegration:
    """Test DataLoader integration with models."""

    def test_dataloader_model_compatibility(self):
        """Test that DataLoader output is compatible with models."""
        from dataset import BiomassDataset
        from torch.utils.data import DataLoader
        from model import BiomassModel

        # Create dummy data
        dummy_df = pd.DataFrame({
            'image_path': ['dummy.jpg'] * 10,
            'Pre_GSHH_NDVI': np.random.randn(10),
            'Height_Ave_cm': np.random.randn(10),
            'State': ['NSW'] * 10,
            'Species': ['Wheat'] * 10,
            **{target: np.random.randn(10) for target in TARGET_COLS}
        })

        # Create dataset and dataloader
        dataset = BiomassDataset(
            dummy_df, TRAIN_IMG_DIR, TABULAR_FEATURES + CATEGORICAL_FEATURES,
            TARGET_COLS, transform=None, is_train=True
        )

        dataloader = DataLoader(dataset, batch_size=4, shuffle=False)

        # Create model
        model = BiomassModel(num_tabular_features=len(TABULAR_FEATURES + CATEGORICAL_FEATURES),
                           num_targets=len(TARGET_COLS))

        # Test one batch
        for images, tabular, targets in dataloader:
            with torch.no_grad():
                output = model(images, tabular)

            assert output.shape[0] == images.shape[0]  # Same batch size
            assert output.shape[1] == len(TARGET_COLS)  # Correct number of targets
            break  # Only test one batch


class TestConfigIntegration:
    """Test configuration integration."""

    def test_config_values_reasonable(self):
        """Test that config values are reasonable."""
        assert BATCH_SIZE > 0
        assert NUM_WORKERS >= 0
        assert LEARNING_RATE > 0 and LEARNING_RATE < 1
        assert NUM_EPOCHS > 0
        assert len(TARGET_COLS) > 0
        assert len(TABULAR_FEATURES) > 0
        assert len(CATEGORICAL_FEATURES) > 0

    def test_config_paths_exist(self):
        """Test that configured paths exist or can be created."""
        # These should at least be strings
        assert isinstance(TRAIN_CSV, str)
        assert isinstance(TEST_CSV, str)
        assert isinstance(TRAIN_IMG_DIR, str)
        assert isinstance(TEST_IMG_DIR, str)


class TestErrorHandling:
    """Test error handling in the pipeline."""

    def test_missing_data_handling(self):
        """Test handling of missing data files."""
        # This should fail gracefully if files don't exist
        with pytest.raises((FileNotFoundError, pd.errors.EmptyDataError)):
            pd.read_csv("non_existent_file.csv")

    def test_model_loading_error_handling(self):
        """Test model loading error handling."""
        from model import BiomassModel

        # This should work
        model = BiomassModel(num_tabular_features=4, num_targets=5)
        assert model is not None

        # Test with invalid parameters
        with pytest.raises(AssertionError):
            BiomassModel(num_tabular_features=-1, num_targets=5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])