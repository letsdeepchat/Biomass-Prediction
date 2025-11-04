import pytest
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import *
from utils import *
from dataset import BiomassDataset
from model import BiomassModel

def test_data_loading():
    """Test data loading and preprocessing"""
    # Create mock data
    mock_data = pd.DataFrame({
        'image_path': ['img1.jpg', 'img2.jpg'],
        'Pre_GSHH_NDVI': [0.5, 0.6],
        'Height_Ave_cm': [10.0, 12.0],
        'State': ['A', 'B'],
        'Species': ['X', 'Y'],
        'Dry_Clover_g': [1.0, 2.0],
        'Dry_Dead_g': [3.0, 4.0],
        'Dry_Green_g': [5.0, 6.0],
        'Dry_Total_g': [7.0, 8.0],
        'GDM_g': [9.0, 10.0]
    })

    # Test tabular feature preparation
    processed, scaler, encoders = prepare_tabular_features(
        mock_data, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
    )

    assert len(processed) == 2
    assert scaler is not None
    assert encoders is not None
    print("✓ Data loading test passed")

def test_model_forward_pass():
    """Test model forward pass"""
    num_tabular = len(TABULAR_FEATURES + CATEGORICAL_FEATURES)
    model = BiomassModel(num_tabular, len(TARGET_COLS))

    # Create mock inputs
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    tabular = torch.randn(batch_size, num_tabular)

    # Forward pass
    outputs = model(images, tabular)

    assert outputs.shape == (batch_size, len(TARGET_COLS))
    print("✓ Model forward pass test passed")

def test_weighted_loss():
    """Test weighted MSE loss"""
    target_weights = [get_target_weights(col) for col in TARGET_COLS]
    criterion = WeightedMSELoss(target_weights)

    batch_size = 2
    predictions = torch.randn(batch_size, len(TARGET_COLS))
    targets = torch.randn(batch_size, len(TARGET_COLS))

    loss = criterion(predictions, targets)

    assert loss.item() >= 0
    print("✓ Weighted loss test passed")

def test_ensemble_predictions():
    """Test ensemble prediction averaging"""
    preds1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    preds2 = np.array([[2.0, 3.0], [4.0, 5.0]])
    predictions_list = [preds1, preds2]

    ensemble_pred = ensemble_predictions(predictions_list)
    expected = np.array([[1.5, 2.5], [3.5, 4.5]])

    np.testing.assert_array_equal(ensemble_pred, expected)
    print("✓ Ensemble predictions test passed")

def test_calculate_weighted_r2():
    """Test weighted R² calculation"""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.1, 2.9])
    weights = np.array([1.0, 1.0, 1.0])

    r2 = calculate_weighted_r2(y_true, y_pred, weights)

    assert isinstance(r2, float)
    assert -1 <= r2 <= 1
    print("✓ Weighted R² test passed")

if __name__ == "__main__":
    test_data_loading()
    test_model_forward_pass()
    test_weighted_loss()
    test_ensemble_predictions()
    test_calculate_weighted_r2()
    print("\nAll tests passed! ✓")
