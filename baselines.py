"""
Baseline models for biomass prediction comparison.
Includes traditional ML models and simple neural networks.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *


def prepare_baseline_data(train_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, StandardScaler, Dict[str, LabelEncoder]]:
    """Prepare data for baseline models (tabular features only)."""

    # Select features
    feature_cols = TABULAR_FEATURES + CATEGORICAL_FEATURES
    target_cols = TARGET_COLS

    # Prepare features
    df_processed, scaler, encoders = prepare_tabular_features(
        train_df, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
    )

    X = df_processed[feature_cols].values
    y = df_processed[target_cols].values

    return X, y, scaler, encoders


def evaluate_baseline_model(model: Any, X: np.ndarray, y: np.ndarray,
                          model_name: str) -> Dict[str, float]:
    """Evaluate a baseline model using cross-validation."""

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    r2_scores = []
    mse_scores = []

    for target_idx in range(y.shape[1]):
        y_target = y[:, target_idx]

        # Cross-validation for this target
        r2_cv = cross_val_score(model, X, y_target, cv=kf, scoring='r2')
        mse_cv = cross_val_score(model, X, y_target, cv=kf,
                               scoring='neg_mean_squared_error')

        r2_scores.append(np.mean(r2_cv))
        mse_scores.append(-np.mean(mse_cv))  # Convert back to positive MSE

    # Average across targets
    results = {
        f'{model_name}_avg_r2': np.mean(r2_scores),
        f'{model_name}_std_r2': np.std(r2_scores),
        f'{model_name}_avg_mse': np.mean(mse_scores),
        f'{model_name}_std_mse': np.std(mse_scores)
    }

    # Individual target scores
    for i, target in enumerate(TARGET_COLS):
        results[f'{model_name}_{target}_r2'] = r2_scores[i]
        results[f'{model_name}_{target}_mse'] = mse_scores[i]

    return results


def get_baseline_models() -> Dict[str, Any]:
    """Get dictionary of baseline models to evaluate."""

    models = {
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.01),
        'RandomForest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=SEED
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=SEED
        ),
        'SVR': SVR(kernel='rbf', C=1.0),
        'LightGBM': lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            random_state=SEED,
            verbosity=-1
        ),
        'XGBoost': xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=SEED,
            verbosity=0
        ),
        'CatBoost': cb.CatBoostRegressor(
            iterations=100,
            learning_rate=0.1,
            depth=6,
            random_state=SEED,
            verbose=False
        )
    }

    return models


def run_baseline_comparison(train_df: pd.DataFrame) -> pd.DataFrame:
    """Run comparison of all baseline models."""

    print("Preparing baseline data...")
    X, y, scaler, encoders = prepare_baseline_data(train_df)

    print(f"Dataset shape: {X.shape}")
    print(f"Targets shape: {y.shape}")

    models = get_baseline_models()
    results = []

    print("\nEvaluating baseline models...")
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        try:
            model_results = evaluate_baseline_model(model, X, y, model_name)
            model_results['model'] = model_name
            results.append(model_results)
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue

    results_df = pd.DataFrame(results)

    # Add model ranking
    results_df = results_df.sort_values(f'{model_name}_avg_r2', ascending=False).reset_index(drop=True)
    results_df['rank'] = range(1, len(results_df) + 1)

    return results_df


def create_neural_baseline(train_df: pd.DataFrame) -> Dict[str, float]:
    """Create a simple neural network baseline."""

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    # Prepare data
    X, y, scaler, encoders = prepare_baseline_data(train_df)

    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)

    # Simple neural network
    class SimpleNN(nn.Module):
        def __init__(self, input_dim: int, output_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, output_dim)
            )

        def forward(self, x):
            return self.net(x)

    # Cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    r2_scores = []

    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val)

        # Create data loaders
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        # Initialize model
        model = SimpleNN(X.shape[1], y.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        # Training
        model.train()
        for epoch in range(50):
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        # Evaluation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_r2 = r2_score(y_val, val_outputs.numpy())
            r2_scores.append(val_r2)

    return {
        'NeuralNetwork_avg_r2': np.mean(r2_scores),
        'NeuralNetwork_std_r2': np.std(r2_scores),
        'model': 'NeuralNetwork'
    }


def generate_baseline_report(train_df: pd.DataFrame, save_path: str = "baseline_comparison.csv") -> pd.DataFrame:
    """Generate comprehensive baseline comparison report."""

    # Run traditional ML baselines
    results_df = run_baseline_comparison(train_df)

    # Add neural network baseline
    try:
        nn_results = create_neural_baseline(train_df)
        nn_df = pd.DataFrame([nn_results])
        results_df = pd.concat([results_df, nn_df], ignore_index=True)
    except Exception as e:
        print(f"Error creating neural network baseline: {e}")

    # Sort by performance
    # Find the avg_r2 column (it will have model name prefix)
    avg_r2_cols = [col for col in results_df.columns if col.endswith('_avg_r2')]
    if avg_r2_cols:
        results_df = results_df.sort_values(avg_r2_cols[0], ascending=False).reset_index(drop=True)
    results_df['rank'] = range(1, len(results_df) + 1)

    # Save results
    results_df.to_csv(save_path, index=False)

    # Print summary
    print("\n" + "="*50)
    print("BASELINE MODEL COMPARISON RESULTS")
    print("="*50)
    if len(results_df) > 0:
        print(f"\nBest performing model: {results_df.iloc[0]['model']}")
        if avg_r2_cols:
            print(f"Best R² Score: {results_df.iloc[0][avg_r2_cols[0]]:.4f}")
            print(f"Std R² Score: {results_df.iloc[0][avg_r2_cols[0].replace('avg', 'std')]:.4f}")

        print("\nTop 5 models:")
        for i, row in results_df.head(5).iterrows():
            if avg_r2_cols:
                print(f"{i+1}. {row['model']}: R² = {row[avg_r2_cols[0]]:.4f} ± {row[avg_r2_cols[0].replace('avg', 'std')]:.4f}")

    print(f"\nDetailed results saved to: {save_path}")

    return results_df


# Alias for backward compatibility
def run_baselines(train_df: pd.DataFrame) -> pd.DataFrame:
    """Alias for run_baseline_comparison for backward compatibility."""
    return run_baseline_comparison(train_df)


if __name__ == "__main__":
    # Load data
    train_df = pd.read_csv(TRAIN_CSV)

    # Pivot to wide format
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Generate baseline comparison
    results = generate_baseline_report(train_df)
    print("\nBaseline comparison completed!")
