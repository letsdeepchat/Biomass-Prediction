import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from dataset import TestDataset
from model import BiomassModel

def predict_test(model, test_loader, device, use_tta=False, tta_transforms=None, n_tta_transforms=5):
    """Make predictions on test set with optional TTA"""
    model.eval()
    all_predictions = []
    all_sample_ids = []

    with torch.no_grad():
        for images, tabular, sample_ids in tqdm(test_loader, desc="Predicting"):
            images, tabular = images.to(device), tabular.to(device)

            if use_tta and tta_transforms:
                predictions = apply_tta(model, images, tabular, tta_transforms, n_tta_transforms)
            else:
                predictions = model(images, tabular)

            predictions = predictions.cpu().numpy()
            all_predictions.extend(predictions)
            all_sample_ids.extend(sample_ids)

    return np.array(all_predictions), all_sample_ids

def predict_ensemble(models, test_loader, device, use_tta=USE_TTA, tta_transforms=None, n_tta_transforms=TTA_TRANSFORMS):
    """Make ensemble predictions"""
    all_predictions = []
    sample_ids = None

    for model in models:
        preds, sids = predict_test(model, test_loader, device, use_tta, tta_transforms, n_tta_transforms)
        all_predictions.append(preds)
        if sample_ids is None:
            sample_ids = sids

    # Average predictions across models
    ensemble_preds = ensemble_predictions(all_predictions)
    return ensemble_preds, sample_ids

def create_submission(predictions, sample_ids, target_cols, output_file='submission.csv'):
    """Create submission file in the required format"""
    # Create submission data
    submission_data = []

    # Each row in predictions corresponds to one image with all targets
    for idx, sample_id in enumerate(sample_ids):
        # Get predictions for this image
        img_predictions = predictions[idx]
        
        # Create entries for each target
        for target_idx, target_name in enumerate(target_cols):
            full_sample_id = f"{sample_id}__{target_name}"
            prediction = img_predictions[target_idx]
            submission_data.append([full_sample_id, prediction])

    # Create DataFrame
    submission_df = pd.DataFrame(submission_data, columns=['sample_id', 'target'])

    # Save to CSV
    submission_df.to_csv(output_file, index=False)
    print(f"Submission saved to {output_file}")
    return submission_df

def main():
    """Main prediction pipeline"""
    set_seed(SEED)

    # Load test data
    test_df = pd.read_csv(TEST_CSV)

    # Load training data to fit scalers/encoders
    train_df = pd.read_csv(TRAIN_CSV)

    # Pivot train data to wide format (one row per image)
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name',
        values='target',
        aggfunc='first'
    ).reset_index()

    # Prepare tabular features (fit on training data)
    train_processed, scaler, encoders = prepare_tabular_features(
        train_df, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
    )

    # For test data, we need to handle missing columns
    # Add dummy State and Species columns if they don't exist
    if 'State' not in test_df.columns:
        test_df['State'] = train_df['State'].mode()[0] if len(train_df) > 0 else 'Unknown'
    if 'Species' not in test_df.columns:
        test_df['Species'] = train_df['Species'].mode()[0] if len(train_df) > 0 else 'Unknown'
    if 'Pre_GSHH_NDVI' not in test_df.columns:
        test_df['Pre_GSHH_NDVI'] = train_df['Pre_GSHH_NDVI'].mean() if len(train_df) > 0 else 0.5
    if 'Height_Ave_cm' not in test_df.columns:
        test_df['Height_Ave_cm'] = train_df['Height_Ave_cm'].mean() if len(train_df) > 0 else 10.0

    # Create sample_id column if it doesn't exist
    if 'sample_id' not in test_df.columns:
        # Extract image name without extension as sample_id
        test_df['sample_id'] = test_df['image_path'].apply(lambda x: os.path.splitext(os.path.basename(x))[0])

    test_processed, _, _ = prepare_tabular_features(
        test_df, CATEGORICAL_FEATURES, TABULAR_FEATURES,
        fit_scaler=False, scaler=scaler, encoders=encoders
    )

    # Create test dataset
    test_transform = get_image_transforms(train=False)
    test_dataset = TestDataset(
        test_processed, TEST_IMG_DIR,
        TABULAR_FEATURES + CATEGORICAL_FEATURES, test_transform
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE == 'cuda' else False
    )

    # Initialize model
    num_tabular = len(TABULAR_FEATURES + CATEGORICAL_FEATURES)
    model = BiomassModel(num_tabular, len(TARGET_COLS)).to(DEVICE)

    # Load best model from training
    model_path = 'best_model_fold_0_model_0.pth'  # Load the first fold's best model
    if not os.path.exists(model_path):
        model_path = 'best_model_fold_0.pth'  # Fallback to old naming
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {model_path}")
    else:
        print("Warning: No saved model found, using untrained model")

    # Make predictions
    predictions, sample_ids = predict_test(model, test_loader, DEVICE)

    # Create submission
    submission_df = create_submission(predictions, sample_ids, TARGET_COLS)

    # Validate submission format
    if os.path.exists(SAMPLE_SUBMISSION):
        sample_submission = pd.read_csv(SAMPLE_SUBMISSION)
        assert len(submission_df) == len(sample_submission), f"Submission length mismatch: {len(submission_df)} vs {len(sample_submission)}"
        assert set(submission_df.columns) == set(sample_submission.columns), "Column mismatch"
        print("Submission format validated successfully!")
    else:
        print("Warning: sample_submission.csv not found, skipping validation")
    
    print(f"Submission shape: {submission_df.shape}")
    print(submission_df.head())

if __name__ == "__main__":
    main()
