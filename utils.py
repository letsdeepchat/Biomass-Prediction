import os
from typing import Dict, List, Optional, Tuple, Union, Any
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_image_transforms(train: bool = True) -> Any:
    """Get image transformations for training/validation"""
    if train:
        return A.Compose([
            A.Resize(224, 224),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

def load_image(image_path: str) -> np.ndarray:
    """Load and preprocess image with caching"""
    image = cv2.imread(image_path)
    if image is None:
        # Return a blank image if loading fails
        image = np.zeros((224, 224, 3), dtype=np.uint8)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def prepare_tabular_features(
    df: pd.DataFrame,
    categorical_features: List[str],
    numerical_features: List[str],
    fit_scaler: bool = True,
    scaler: Optional[StandardScaler] = None,
    encoders: Optional[Dict[str, LabelEncoder]] = None
) -> Tuple[pd.DataFrame, Optional[StandardScaler], Optional[Dict[str, LabelEncoder]]]:
    """Prepare tabular features with encoding and scaling"""
    df_processed = df.copy()

    # Encode categorical features
    if encoders is None:
        encoders = {}
        for col in categorical_features:
            encoders[col] = LabelEncoder()
            df_processed[col] = encoders[col].fit_transform(df_processed[col])
    else:
        for col in categorical_features:
            df_processed[col] = encoders[col].transform(df_processed[col])

    # Scale numerical features
    if fit_scaler:
        scaler = StandardScaler()
        df_processed[numerical_features] = scaler.fit_transform(df_processed[numerical_features])
    else:
        if scaler is not None:
            df_processed[numerical_features] = scaler.transform(df_processed[numerical_features])

    return df_processed, scaler, encoders

def calculate_weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Calculate weighted R² score as per competition metric"""
    # Calculate weighted mean
    weighted_mean = np.average(y_true, weights=weights)

    # Calculate SS_res and SS_tot
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    ss_tot = np.sum(weights * (y_true - weighted_mean) ** 2)

    # Calculate R²
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    return r2

def get_target_weights(target_name: str) -> float:
    """Get weights for different target types"""
    weight_map: Dict[str, float] = {
        'Dry_Clover_g': 0.1,
        'Dry_Dead_g': 0.1,
        'Dry_Green_g': 0.1,
        'GDM_g': 0.2,
        'Dry_Total_g': 0.5
    }
    return weight_map.get(target_name, 1.0)

class WeightedMSELoss(nn.Module):
    """Weighted MSE Loss for multi-target regression"""
    def __init__(self, target_weights: List[float]):
        super(WeightedMSELoss, self).__init__()
        self.weights = torch.tensor(target_weights, dtype=torch.float32)

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        device = predictions.device
        self.weights = self.weights.to(device)
        loss = torch.mean(self.weights * (predictions - targets) ** 2)
        return loss

def objective_function(trial):
    """Objective function for Optuna hyperparameter tuning"""
    from train import train_ensemble_model
    import pandas as pd
    from config import HYPERPARAMS, LEARNING_RATE, DROPOUT, HIDDEN_DIM, BACKBONE, BATCH_SIZE, NUM_EPOCHS, TRAIN_CSV, TRAIN_IMG_DIR, USE_WEIGHTED_LOSS

    # Sample hyperparameters
    lr = trial.suggest_float('learning_rate', HYPERPARAMS['learning_rate'][0], HYPERPARAMS['learning_rate'][1], log=True)
    dropout = trial.suggest_float('dropout', HYPERPARAMS['dropout'][0], HYPERPARAMS['dropout'][1])
    hidden_dim = trial.suggest_int('hidden_dim', HYPERPARAMS['hidden_dim'][0], HYPERPARAMS['hidden_dim'][1])
    backbone = trial.suggest_categorical('backbone', HYPERPARAMS['backbone'])
    batch_size = trial.suggest_int('batch_size', HYPERPARAMS['batch_size'][0], HYPERPARAMS['batch_size'][1])
    num_epochs = trial.suggest_int('num_epochs', HYPERPARAMS['num_epochs'][0], HYPERPARAMS['num_epochs'][1])

    # Update global config temporarily
    global LEARNING_RATE, DROPOUT, HIDDEN_DIM, BACKBONE, BATCH_SIZE, NUM_EPOCHS
    old_lr, old_dropout, old_hidden, old_backbone, old_batch, old_epochs = LEARNING_RATE, DROPOUT, HIDDEN_DIM, BACKBONE, BATCH_SIZE, NUM_EPOCHS
    LEARNING_RATE, DROPOUT, HIDDEN_DIM, BACKBONE, BATCH_SIZE, NUM_EPOCHS = lr, dropout, hidden_dim, backbone, batch_size, num_epochs

    try:
        # Load data
        train_df = pd.read_csv(TRAIN_CSV)
        train_df = train_df.pivot_table(
            index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            columns='target_name', values='target', aggfunc='first'
        ).reset_index()

        # Train with reduced folds for tuning
        scores, _ = train_ensemble_model(train_df, TRAIN_IMG_DIR, k_folds=3, use_ensemble=False, use_weighted_loss=USE_WEIGHTED_LOSS, use_wandb=False)
        score = np.mean(scores)
    finally:
        # Restore original values
        LEARNING_RATE, DROPOUT, HIDDEN_DIM, BACKBONE, BATCH_SIZE, NUM_EPOCHS = old_lr, old_dropout, old_hidden, old_backbone, old_batch, old_epochs

    return score

def tune_hyperparameters(objective_func, n_trials: int = 50):
    """Hyperparameter tuning using Optuna"""
    import optuna
    study = optuna.create_study(direction='maximize')
    study.optimize(objective_func, n_trials=n_trials)
    return study.best_params

def ensemble_predictions(predictions_list: List[np.ndarray]) -> np.ndarray:
    """Average predictions from multiple models"""
    return np.mean(predictions_list, axis=0)

def apply_tta(model: nn.Module, images: torch.Tensor, tabular: torch.Tensor, transforms: A.Compose, n_transforms: int) -> torch.Tensor:
    """Apply test-time augmentation"""
    predictions = []
    for _ in range(n_transforms):
        aug_images = []
        for img in images:
            img_np = img.permute(1, 2, 0).cpu().numpy()
            aug_img = transforms(image=img_np)['image']
            aug_images.append(aug_img)
        aug_images = torch.stack(aug_images).to(images.device)
        with torch.no_grad():
            pred = model(aug_images, tabular)
            predictions.append(pred)
    return torch.mean(torch.stack(predictions), dim=0)

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filename: str
) -> None:
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filename)

def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    filename: str
) -> Tuple[torch.nn.Module, torch.optim.Optimizer, int, float]:
    """Load model checkpoint"""
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    return model, optimizer, epoch, loss