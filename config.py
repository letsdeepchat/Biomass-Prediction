import os
from typing import List
import torch

# Data paths
DATA_DIR = 'c:/Users/deepa/Documents/BIO'
TRAIN_CSV = os.path.join(DATA_DIR, 'train.csv')
TEST_CSV = os.path.join(DATA_DIR, 'test.csv')
SAMPLE_SUBMISSION = os.path.join(DATA_DIR, 'sample_submission.csv')
TRAIN_IMG_DIR = os.path.join(DATA_DIR, 'train')
TEST_IMG_DIR = os.path.join(DATA_DIR, 'test')

# Model parameters
IMG_SIZE = 224
BATCH_SIZE = 64  # Increased batch size for better GPU utilization
NUM_WORKERS = min(8, os.cpu_count() or 4)  # Adaptive workers based on CPU count
LEARNING_RATE = 1e-4
NUM_EPOCHS = 20  # Reduced for faster testing, can be increased for production
PATIENCE = 10

# Target columns
TARGET_COLS: List[str] = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']

# Feature columns
TABULAR_FEATURES: List[str] = ['Pre_GSHH_NDVI', 'Height_Ave_cm']
CATEGORICAL_FEATURES: List[str] = ['State', 'Species']

# Model architecture
BACKBONE = 'efficientnet_b0'
HIDDEN_DIM = 512
DROPOUT = 0.3

# Training
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 42

# Hyperparameters for tuning
HYPERPARAMS = {
    'learning_rate': [1e-5, 1e-3],
    'dropout': [0.1, 0.5],
    'hidden_dim': [256, 1024],
    'backbone': ['efficientnet_b0', 'efficientnet_b1', 'resnet50'],
    'batch_size': [32, 128],
    'num_epochs': [10, 50]
}

# Advanced training settings
USE_WEIGHTED_LOSS = True
USE_ENSEMBLE = True
USE_TTA = True
USE_WANDB = False  # Set to False by default to avoid wandb login issues
WANDB_PROJECT = 'biomass-prediction'
NUM_MODELS_ENSEMBLE = 3
TTA_TRANSFORMS = 5
