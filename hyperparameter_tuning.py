"""
Hyperparameter tuning module using Optuna for biomass prediction model.
"""

import os
import optuna
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from dataset import BiomassDataset
from model import BiomassModel
from train import train_epoch, validate_epoch


def objective(trial: optuna.Trial) -> float:
    """Objective function for Optuna hyperparameter optimization."""

    # Hyperparameter search space
    learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
    hidden_dim = trial.suggest_categorical('hidden_dim', [256, 512, 768, 1024])
    dropout = trial.suggest_float('dropout', 0.1, 0.5, step=0.1)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    # Update config with trial parameters
    global BATCH_SIZE, HIDDEN_DIM, DROPOUT, LEARNING_RATE
    original_batch_size = BATCH_SIZE
    original_hidden_dim = HIDDEN_DIM
    original_dropout = DROPOUT
    original_learning_rate = LEARNING_RATE

    BATCH_SIZE = batch_size
    HIDDEN_DIM = hidden_dim
    DROPOUT = dropout
    LEARNING_RATE = learning_rate

    try:
        # Load and prepare data
        train_df = pd.read_csv(TRAIN_CSV)
        train_df = train_df.pivot_table(
            index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            columns='target_name', values='target', aggfunc='first'
        ).reset_index()

        # Prepare features
        train_processed, scaler, encoders = prepare_tabular_features(
            train_df, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
        )

        # Cross-validation
        kf = KFold(n_splits=3, shuffle=True, random_state=SEED)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(train_processed)):
            train_fold = train_processed.iloc[train_idx].reset_index(drop=True)
            val_fold = train_processed.iloc[val_idx].reset_index(drop=True)

            # Create datasets
            train_transform = get_image_transforms(train=True)
            val_transform = get_image_transforms(train=False)

            train_dataset = BiomassDataset(
                train_fold, TRAIN_IMG_DIR, TABULAR_FEATURES + CATEGORICAL_FEATURES,
                TARGET_COLS, train_transform, is_train=True
            )
            val_dataset = BiomassDataset(
                val_fold, TRAIN_IMG_DIR, TABULAR_FEATURES + CATEGORICAL_FEATURES,
                TARGET_COLS, val_transform, is_train=True
            )

            # Create dataloaders
            train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                    num_workers=NUM_WORKERS, pin_memory=True)
            val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=True)

            # Initialize model
            num_tabular = len(TABULAR_FEATURES + CATEGORICAL_FEATURES)
            model = BiomassModel(num_tabular, len(TARGET_COLS)).to(DEVICE)

            # Loss and optimizer
            criterion = nn.MSELoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                        weight_decay=weight_decay)

            # Training loop (simplified for tuning)
            best_r2 = -np.inf
            patience_counter = 0
            max_epochs = 10  # Reduced for faster tuning

            for epoch in range(max_epochs):
                train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
                val_loss, val_r2, _ = validate_epoch(model, val_loader, criterion, DEVICE)

                if val_r2 > best_r2:
                    best_r2 = val_r2
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= 3:  # Early stopping
                    break

            fold_scores.append(best_r2)

        # Return average R² across folds
        avg_score = np.mean(fold_scores)

        # Report intermediate results
        trial.report(avg_score, step=0)

        # Handle pruning
        if trial.should_prune():
            raise optuna.TrialPruned()

        return avg_score

    finally:
        # Restore original config values
        BATCH_SIZE = original_batch_size
        HIDDEN_DIM = original_hidden_dim
        DROPOUT = original_dropout
        LEARNING_RATE = original_learning_rate


def run_hyperparameter_tuning(n_trials: int = 50, study_name: str = "biomass_prediction") -> dict:
    """Run hyperparameter tuning with Optuna."""

    # Create study
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner()
    )

    # Optimize
    study.optimize(objective, n_trials=n_trials, timeout=3600)  # 1 hour timeout

    # Print results
    print("Best trial:")
    trial = study.best_trial
    print(f"  Value: {trial.value:.4f}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    # Save study
    study.trials_dataframe().to_csv(f"{study_name}_trials.csv", index=False)

    return trial.params


if __name__ == "__main__":
    # Run hyperparameter tuning
    best_params = run_hyperparameter_tuning(n_trials=20)  # Reduced for demo

    # Update config with best parameters
    config_updates = f"""
# Best hyperparameters found by Optuna
BATCH_SIZE = {best_params['batch_size']}
HIDDEN_DIM = {best_params['hidden_dim']}
DROPOUT = {best_params['dropout']}
LEARNING_RATE = {best_params['learning_rate']}
"""

    print("Config updates:")
    print(config_updates)

    # Optionally save to config file
    with open("config_best.py", "w") as f:
        f.write(config_updates)