import os
from typing import List, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from dataset import BiomassDataset
from model import BiomassModel

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_wandb: bool = False
) -> float:
    """Train for one epoch"""
    model.train()
    running_loss = 0.0

    for images, tabular, targets in tqdm(dataloader, desc="Training"):
        images, tabular, targets = images.to(device, non_blocking=True), tabular.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(images, tabular)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        
        # Gradient clipping for stability
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        if use_wandb:
            import wandb
            wandb.log({"train_loss": loss.item()})

    return running_loss / len(dataloader)

def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, List[float]]:
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for images, tabular, targets in tqdm(dataloader, desc="Validating"):
            images, tabular, targets = images.to(device, non_blocking=True), tabular.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            with torch.cuda.amp.autocast():
                outputs = model(images, tabular)
                loss = criterion(outputs, targets)

            running_loss += loss.item()
            all_targets.append(targets.cpu().numpy())
            all_predictions.append(outputs.cpu().numpy())

    # Concatenate all batches
    all_targets = np.concatenate(all_targets, axis=0)
    all_predictions = np.concatenate(all_predictions, axis=0)

    # Calculate weighted R² for each target and average
    target_weights = [get_target_weights(TARGET_COLS[i]) for i in range(len(TARGET_COLS))]
    r2_scores = []

    for i in range(len(TARGET_COLS)):
        weights = np.full(len(all_targets), target_weights[i])
        r2 = calculate_weighted_r2(all_targets[:, i], all_predictions[:, i], weights)
        r2_scores.append(r2)

    avg_r2 = np.mean(r2_scores)

    return running_loss / len(dataloader), avg_r2, r2_scores

def train_ensemble_model(train_df: pd.DataFrame, img_dir: str, k_folds: int = 5, use_ensemble: bool = USE_ENSEMBLE, use_weighted_loss: bool = USE_WEIGHTED_LOSS, use_wandb: bool = USE_WANDB) -> Tuple[List[float], List[BiomassModel]]:
    """Train ensemble model with cross-validation and advanced features"""
    set_seed(SEED)

    if use_wandb:
        import wandb
        wandb.init(project=WANDB_PROJECT, config={
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "backbone": BACKBONE,
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT
        })

    # Prepare data
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=SEED)
    fold_scores = []
    models = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
        print(f"\nFold {fold + 1}/{k_folds}")

        # Split data
        train_fold = train_df.iloc[train_idx].reset_index(drop=True)
        val_fold = train_df.iloc[val_idx].reset_index(drop=True)

        # Prepare tabular features
        train_processed, scaler, encoders = prepare_tabular_features(
            train_fold, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
        )
        val_processed, _, _ = prepare_tabular_features(
            val_fold, CATEGORICAL_FEATURES, TABULAR_FEATURES,
            fit_scaler=False, scaler=scaler, encoders=encoders
        )

        # Create datasets
        train_transform = get_image_transforms(train=True)
        val_transform = get_image_transforms(train=False)

        train_dataset = BiomassDataset(
            train_processed, img_dir, TABULAR_FEATURES + CATEGORICAL_FEATURES,
            TARGET_COLS, train_transform, is_train=True
        )
        val_dataset = BiomassDataset(
            val_processed, img_dir, TABULAR_FEATURES + CATEGORICAL_FEATURES,
            TARGET_COLS, val_transform, is_train=True
        )

        # Create dataloaders with optimizations
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True if DEVICE == 'cuda' else False,
            persistent_workers=True if NUM_WORKERS > 0 else False
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True if DEVICE == 'cuda' else False,
            persistent_workers=True if NUM_WORKERS > 0 else False
        )

        # Initialize models for ensemble
        num_tabular = len(TABULAR_FEATURES + CATEGORICAL_FEATURES)
        fold_models = []
        fold_scores_fold = []

        for model_idx in range(NUM_MODELS_ENSEMBLE if use_ensemble else 1):
            # Initialize model with different seeds for diversity
            set_seed(SEED + fold * 10 + model_idx)
            model = BiomassModel(num_tabular, len(TARGET_COLS)).to(DEVICE)

            # Loss and optimizer
            if use_weighted_loss:
                target_weights = [get_target_weights(col) for col in TARGET_COLS]
                criterion = WeightedMSELoss(target_weights)
            else:
                criterion = nn.MSELoss()

            optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

            # Enable mixed precision training
            scaler = torch.cuda.amp.GradScaler()

            # Training loop
            best_r2 = -np.inf
            patience_counter = 0

            for epoch in range(NUM_EPOCHS):
                train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE, scaler, use_wandb)
                val_loss, val_r2, _ = validate_epoch(model, val_loader, criterion, DEVICE)
                
                # Step scheduler after epoch (not per batch)
                scheduler.step()

                if use_wandb:
                    wandb.log({"val_loss": val_loss, "val_r2": val_r2, "epoch": epoch, "learning_rate": optimizer.param_groups[0]['lr']})

                print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val R²: {val_r2:.4f}")

                if val_r2 > best_r2:
                    best_r2 = val_r2
                    patience_counter = 0
                    save_checkpoint(model, optimizer, epoch, val_loss, f'best_model_fold_{fold}_model_{model_idx}.pth')
                else:
                    patience_counter += 1

                if patience_counter >= PATIENCE:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            fold_models.append(model)
            fold_scores_fold.append(best_r2)
            print(f"Model {model_idx + 1} best R²: {best_r2:.4f}")

        # Average scores for fold
        avg_fold_score = np.mean(fold_scores_fold)
        fold_scores.append(avg_fold_score)
        models.extend(fold_models)
        print(f"Fold {fold + 1} average R²: {avg_fold_score:.4f}")

    if use_wandb:
        wandb.finish()

    print(f"\nAverage R² across folds: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    return fold_scores, models

def train_model(train_df: pd.DataFrame, img_dir: str, k_folds: int = 5) -> List[float]:
    """Backward compatibility wrapper"""
    scores, _ = train_ensemble_model(train_df, img_dir, k_folds)
    return scores

if __name__ == "__main__":
    # Load data
    train_df = pd.read_csv(TRAIN_CSV)

    # Train model
    scores = train_model(train_df, TRAIN_IMG_DIR)
    print("Training completed!")
