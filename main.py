import os
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from train import train_model
from predict import main as predict_main

# Optional imports with fallbacks
try:
    from baselines import run_baseline_comparison
    BASELINES_AVAILABLE = True
except ImportError as e:
    BASELINES_AVAILABLE = False
    print(f"Warning: Baselines module not available: {e}")

try:
    from utils import tune_hyperparameters, objective_function
    TUNING_AVAILABLE = True
except ImportError:
    TUNING_AVAILABLE = False
    print("Warning: Hyperparameter tuning not available")

try:
    from tests import *
    TESTS_AVAILABLE = True
except ImportError:
    TESTS_AVAILABLE = False
    print("Warning: Test module not available")

def prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare and explore the data"""
    print("Loading data...")

    # Load datasets
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    sample_submission = pd.read_csv(SAMPLE_SUBMISSION)

    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")
    print(f"Sample submission shape: {sample_submission.shape}")

    # Pivot train data to wide format (one row per image)
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name',
        values='target',
        aggfunc='first'
    ).reset_index()

    # Rename columns to match TARGET_COLS (they should already match after pivot)
    print(f"Train shape after pivot: {train_df.shape}")

    # Basic statistics
    print("\nTrain data info:")
    print(train_df.describe())

    print("\nTarget column statistics:")
    for col in TARGET_COLS:
        if col in train_df.columns:
            print(f"{col}: mean={train_df[col].mean():.2f}, std={train_df[col].std():.2f}, min={train_df[col].min():.2f}, max={train_df[col].max():.2f}")

    # Check for missing values
    print("\nMissing values in train:")
    print(train_df.isnull().sum())

    # Species distribution
    print("\nSpecies distribution:")
    print(train_df['Species'].value_counts())

    # State distribution
    print("\nState distribution:")
    print(train_df['State'].value_counts())

    return train_df, test_df, sample_submission

def main() -> None:
    """Main execution function with enhanced features"""
    print("CSIRO Biomass Prediction Pipeline - Enhanced Version")
    print("=" * 60)

    try:
        # Prepare data
        train_df, test_df, sample_submission = prepare_data()

        # Run baseline comparisons (if available)
        if BASELINES_AVAILABLE:
            print("\nRunning baseline models...")
            try:
                baseline_results = run_baseline_comparison(train_df)
                print(f"Baseline comparison completed. Best model: {baseline_results.iloc[0]['model'] if len(baseline_results) > 0 else 'N/A'}")
            except Exception as e:
                print(f"Error running baselines: {e}")
        else:
            print("\nSkipping baseline models (dependencies not available)")

        # Hyperparameter tuning (if available)
        if TUNING_AVAILABLE:
            print("\nPerforming hyperparameter tuning...")
            try:
                best_params = tune_hyperparameters(objective_function, n_trials=10)
                print(f"Best hyperparameters: {best_params}")
            except Exception as e:
                print(f"Error during hyperparameter tuning: {e}")
        else:
            print("\nSkipping hyperparameter tuning (dependencies not available)")

        # Train model with optimizations
        print("\nStarting model training with optimizations...")
        scores = train_model(train_df, TRAIN_IMG_DIR, k_folds=3)

        # Make predictions
        print("\nGenerating predictions...")
        predict_main()

        # Performance report
        print("\n" + "="*50)
        print("PERFORMANCE REPORT")
        print("="*50)
        print(f"Average CV R² Score: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        print(f"Best Fold Score: {max(scores):.4f}")
        print(f"Worst Fold Score: {min(scores):.4f}")
        print("\nModel successfully trained and predictions generated!")

    except Exception as e:
        print(f"Error in pipeline execution: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

    print("\nEnhanced pipeline completed successfully!")

if __name__ == "__main__":
    main()
