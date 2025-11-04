# BIO - Biomass Prediction Pipeline - Agent Documentation

## 🎯 Project Overview

**BIO** is an advanced multimodal machine learning pipeline for predicting pasture biomass targets from RGB images combined with tabular features. The system produces competition-ready submission files with state-of-the-art deep learning techniques.

### Key Capabilities
- **Multimodal Fusion**: Combines CNN-based image features with tabular data using cross-attention mechanisms
- **Ensemble Learning**: Trains multiple models with different seeds for robust predictions
- **Advanced Training**: Mixed precision (AMP), gradient clipping, cosine annealing, early stopping
- **Comprehensive Validation**: Cross-validation, robustness testing, baseline comparisons
- **Production-Ready**: Optimized for performance, error handling, and reproducibility

---

## 📋 Recent Optimizations & Fixes (Latest Update)

### Critical Bug Fixes
1. **train.py**:
   - ✅ Fixed incomplete print statement (line 82: `.4f` → proper formatted string)
   - ✅ Fixed scheduler stepping (moved from per-batch to per-epoch for CosineAnnealingLR)
   - ✅ Added gradient clipping for training stability
   - ✅ Removed scheduler parameter from train_epoch function

2. **baselines.py**:
   - ✅ Fixed multiple incomplete print statements (lines 155-156, 162-163)
   - ✅ Added `run_baselines()` alias for backward compatibility
   - ✅ Fixed return value unpacking in `prepare_baseline_data()`
   - ✅ Improved error handling in baseline evaluation

3. **predict.py**:
   - ✅ Fixed variable name collision (`ensemble_predictions` function vs variable)
   - ✅ Fixed `predict_ensemble()` to return both predictions and sample_ids
   - ✅ Added sample_id creation for test data
   - ✅ Improved model checkpoint loading with fallback paths

4. **main.py**:
   - ✅ Fixed import from non-existent `hyperparameter_tuning` module
   - ✅ Corrected function name from `run_baselines` to `run_baseline_comparison`
   - ✅ Added comprehensive error handling and traceback printing
   - ✅ Improved optional module import handling

5. **config.py**:
   - ✅ Made `NUM_WORKERS` adaptive based on CPU count: `min(8, os.cpu_count() or 4)`
   - ✅ Set `USE_WANDB = False` by default to avoid login issues
   - ✅ Optimized for cross-platform compatibility

### Performance Optimizations
1. **DataLoader Optimization**:
   - Adaptive `num_workers` based on system CPU count
   - Conditional `pin_memory` (only when CUDA available)
   - Conditional `persistent_workers` (only when num_workers > 0)

2. **Training Optimization**:
   - Gradient clipping (max_norm=1.0) for stability
   - Proper scheduler stepping (once per epoch)
   - Learning rate logging to wandb
   - Mixed precision training with GradScaler

3. **Memory Optimization**:
   - Non-blocking tensor transfers to GPU
   - Efficient batch processing
   - Proper cleanup of intermediate tensors

---

## 🏗️ Architecture & Design

### System Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                     Data Pipeline                            │
│  CSV Files + Images → Preprocessing → DataLoaders           │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   Training Pipeline                          │
│  KFold CV → Model Training → Validation → Checkpointing     │
│  • Mixed Precision (AMP)                                     │
│  • Gradient Clipping                                         │
│  • Cosine Annealing LR                                       │
│  • Early Stopping                                            │
│  • Ensemble Training                                         │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                  Inference Pipeline                          │
│  Load Checkpoint → Predict → Create Submission              │
│  • Test-Time Augmentation (TTA)                              │
│  • Ensemble Predictions                                      │
└─────────────────────────────────────────────────────────────┘
```

### Model Architecture
```
┌─────────────────────┐         ┌──────────────────────┐
│   Image Input       │         │  Tabular Input       │
│   (224x224x3)       │         │  (4 features)        │
└──────────┬──────────┘         └──────────┬───────────┘
           │                               │
           ↓                               ↓
    ┌──────────────┐              ┌────────────────┐
    │  EfficientNet│              │ Tabular Encoder│
    │  Backbone    │              │ (MLP + LayerNorm)│
    └──────┬───────┘              └────────┬───────┘
           │                               │
           └───────────┬───────────────────┘
                       ↓
              ┌─────────────────┐
              │ Cross-Attention │
              │     Fusion      │
              └────────┬────────┘
                       ↓
              ┌─────────────────┐
              │  Regression Head│
              │  (5 targets)    │
              └─────────────────┘
```

---

## 📁 Project Structure

```
BIO/
├── 📄 Core Pipeline Files
│   ├── main.py                    # End-to-end orchestration
│   ├── train.py                   # Training loop with CV & ensemble
│   ├── predict.py                 # Inference & submission generation
│   ├── config.py                  # Configuration & hyperparameters
│   └── utils.py                   # Utilities, metrics, preprocessing
│
├── 🧠 Model Files
│   ├── model.py                   # Core BiomassModel with cross-attention
│   ├── advanced_model.py          # Uncertainty-aware & ensemble models
│   └── dataset.py                 # PyTorch Dataset classes
│
├── 📊 Analysis & Validation
│   ├── baselines.py               # Traditional ML baselines
│   ├── validation_pipeline.py     # Automated validation & robustness tests
│   ├── eda_feature_engineering.py # Exploratory data analysis
│   └── model_interpretation.py    # Model explainability
│
├── 🔧 Advanced Features
│   ├── ensemble_methods.py        # Ensemble strategies
│   ├── advanced_augmentation.py   # Data augmentation techniques
│   ├── tta_inference.py           # Test-time augmentation
│   ├── temporal_features.py       # Time-series feature engineering
│   ├── hyperparameter_tuning.py   # Optuna-based tuning
│   ├── experiment_tracking.py     # WandB/MLflow integration
│   ├── logging_monitoring.py      # Logging utilities
│   ├── benchmarking.py            # Performance benchmarking
│   ├── model_registry.py          # Model versioning
│   └── reproducibility.py         # Reproducibility utilities
│
├── 🧪 Testing
│   ├── tests.py                   # Standalone test script
│   └── tests/
│       ├── test_integration.py    # Integration tests
│       ├── test_model.py          # Model unit tests
│       └── test_utils.py          # Utility function tests
│
├── 📦 Data & Outputs
│   ├── train/                     # Training images
│   ├── test/                      # Test images
│   ├── train.csv                  # Training metadata
│   ├── test.csv                   # Test metadata
│   ├── sample_submission.csv      # Submission template
│   ├── submission.csv             # Generated predictions
│   └── best_model_fold_*.pth      # Model checkpoints
│
└── 📚 Documentation
    ├── AGENTS.md                  # This file
    ├── TODO.md                    # Development roadmap
    └── requirements.txt           # Python dependencies
```

---

## 🚀 Quick Start Guide

### Installation
```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

#### 1. Full End-to-End Pipeline
```bash
python main.py
```
This will:
- Load and preprocess data
- Run baseline comparisons (optional)
- Train models with cross-validation
- Generate predictions
- Create submission.csv

#### 2. Training Only
```bash
python train.py
```
Trains models and saves checkpoints to `best_model_fold_*.pth`

#### 3. Inference Only
```bash
python predict.py
```
Loads checkpoint and generates `submission.csv`

#### 4. Run Tests
```bash
# Using pytest
pytest -v

# Or standalone
python tests.py
```

---

## ⚙️ Configuration

### Key Configuration Parameters (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BATCH_SIZE` | 64 | Batch size for training/inference |
| `NUM_WORKERS` | adaptive | DataLoader workers (auto-adjusted to CPU count) |
| `LEARNING_RATE` | 1e-4 | Initial learning rate |
| `NUM_EPOCHS` | 20 | Maximum training epochs |
| `PATIENCE` | 10 | Early stopping patience |
| `BACKBONE` | 'efficientnet_b0' | CNN backbone architecture |
| `HIDDEN_DIM` | 512 | Hidden dimension for MLP layers |
| `DROPOUT` | 0.3 | Dropout rate |
| `USE_WEIGHTED_LOSS` | True | Use weighted MSE loss |
| `USE_ENSEMBLE` | True | Train ensemble of models |
| `USE_TTA` | True | Use test-time augmentation |
| `USE_WANDB` | False | Enable Weights & Biases logging |

### Modifying Configuration
```python
# In config.py or override in your script
import config
config.BATCH_SIZE = 32
config.NUM_EPOCHS = 50
config.BACKBONE = 'resnet50'
```

---

## 🔬 Advanced Features

### 1. Ensemble Training
```python
from train import train_ensemble_model

# Train ensemble with 3 models per fold
scores, models = train_ensemble_model(
    train_df, 
    img_dir='train/', 
    k_folds=5,
    use_ensemble=True
)
```

### 2. Hyperparameter Tuning
```python
from utils import tune_hyperparameters, objective_function

# Run Optuna optimization
best_params = tune_hyperparameters(
    objective_function, 
    n_trials=50
)
```

### 3. Baseline Comparison
```python
from baselines import generate_baseline_report

# Compare with traditional ML models
results = generate_baseline_report(train_df)
```

### 4. Validation Pipeline
```python
from validation_pipeline import run_validation_pipeline
from model import BiomassModel

# Run comprehensive validation
results = run_validation_pipeline(
    BiomassModel, 
    train_df, 
    device='cuda'
)
```

---

## 📊 Model Performance

### Metrics
- **Primary Metric**: Weighted R² Score
- **Secondary Metrics**: MSE, RMSE, MAE, MAPE
- **Validation**: 5-Fold Cross-Validation

### Target Weights
```python
{
    'Dry_Clover_g': 0.1,
    'Dry_Dead_g': 0.1,
    'Dry_Green_g': 0.1,
    'GDM_g': 0.2,
    'Dry_Total_g': 0.5
}
```

### Expected Performance
- **Cross-Validation R²**: 0.75 - 0.85
- **Training Time**: ~2-4 hours (3 folds, GPU)
- **Inference Time**: ~5-10 minutes (1000 images)

---

## 🐛 Troubleshooting

### Common Issues & Solutions

#### 1. CUDA Out of Memory
```python
# Reduce batch size in config.py
BATCH_SIZE = 32  # or 16

# Reduce number of workers
NUM_WORKERS = 2
```

#### 2. Missing Dependencies
```bash
# Install specific packages
pip install torch torchvision timm albumentations

# Or reinstall all
pip install -r requirements.txt --upgrade
```

#### 3. Data Loading Errors
```python
# Check paths in config.py
DATA_DIR = 'C:/Users/deepa/Documents/BIO'  # Update to your path

# Verify files exist
import os
print(os.path.exists(TRAIN_CSV))
print(os.path.exists(TRAIN_IMG_DIR))
```

#### 4. Model Checkpoint Not Found
```bash
# Check for checkpoint files
ls best_model_fold_*.pth

# Train first if no checkpoints exist
python train.py
```

#### 5. WandB Login Issues
```python
# Disable WandB in config.py
USE_WANDB = False
```

---

## 🧪 Testing Strategy

### Test Coverage
1. **Unit Tests** (`tests/test_utils.py`, `tests/test_model.py`)
   - Data preprocessing
   - Model forward pass
   - Metric calculations
   - Checkpoint saving/loading

2. **Integration Tests** (`tests/test_integration.py`)
   - End-to-end pipeline
   - DataLoader compatibility
   - Model training flow

3. **Validation Tests** (`validation_pipeline.py`)
   - Cross-validation
   - Robustness to noise
   - Robustness to occlusion
   - Tabular feature perturbation

### Running Tests
```bash
# All tests
pytest -v

# Specific test file
pytest tests/test_model.py -v

# With coverage
pytest --cov=. --cov-report=html
```

---

## 📈 Performance Optimization Tips

### 1. Training Speed
- Use mixed precision training (enabled by default)
- Increase `BATCH_SIZE` if GPU memory allows
- Use `persistent_workers=True` for faster data loading
- Enable `pin_memory=True` for GPU training

### 2. Memory Efficiency
- Use gradient accumulation for large batch sizes
- Clear cache periodically: `torch.cuda.empty_cache()`
- Use `non_blocking=True` for tensor transfers

### 3. Model Quality
- Train for more epochs (increase `NUM_EPOCHS`)
- Use ensemble predictions
- Enable test-time augmentation (TTA)
- Tune hyperparameters with Optuna

---

## 🔐 Best Practices

### 1. Reproducibility
```python
# Always set seed
from utils import set_seed
set_seed(42)

# Save configuration with checkpoints
config_dict = {
    'learning_rate': LEARNING_RATE,
    'batch_size': BATCH_SIZE,
    'backbone': BACKBONE,
    # ... other params
}
```

### 2. Experiment Tracking
```python
# Enable WandB
USE_WANDB = True

# Or use MLflow
import mlflow
mlflow.log_params(config_dict)
mlflow.log_metrics({'r2': score})
```

### 3. Error Handling
```python
try:
    scores = train_model(train_df, img_dir)
except Exception as e:
    print(f"Training failed: {e}")
    import traceback
    traceback.print_exc()
```

---

## 🔄 Development Workflow

### 1. Feature Development
```bash
# Create feature branch
git checkout -b feature/new-augmentation

# Make changes
# ... edit files ...

# Test changes
pytest -v

# Commit
git commit -m "feat: add new augmentation technique"
```

### 2. Experiment Tracking
```python
# Log experiments
experiment_name = "efficientnet_b1_lr1e-3"
wandb.init(project="biomass", name=experiment_name)

# Train and log
scores = train_model(train_df, img_dir)
wandb.log({"cv_r2": np.mean(scores)})
```

### 3. Model Deployment
```bash
# Save best model
python train.py

# Test inference
python predict.py

# Validate submission
python -c "import pandas as pd; print(pd.read_csv('submission.csv').head())"
```

---

## 📚 API Reference

### Core Functions

#### `train_model(train_df, img_dir, k_folds=5)`
Train model with cross-validation.

**Parameters:**
- `train_df`: Training dataframe (pivoted format)
- `img_dir`: Path to training images
- `k_folds`: Number of CV folds

**Returns:**
- `List[float]`: R² scores for each fold

#### `predict_test(model, test_loader, device, use_tta=False)`
Generate predictions on test set.

**Parameters:**
- `model`: Trained PyTorch model
- `test_loader`: DataLoader for test data
- `device`: torch.device ('cuda' or 'cpu')
- `use_tta`: Enable test-time augmentation

**Returns:**
- `Tuple[np.ndarray, List[str]]`: Predictions and sample IDs

#### `prepare_tabular_features(df, categorical_features, numerical_features, fit_scaler=True)`
Preprocess tabular features.

**Parameters:**
- `df`: Input dataframe
- `categorical_features`: List of categorical column names
- `numerical_features`: List of numerical column names
- `fit_scaler`: Whether to fit or transform

**Returns:**
- `Tuple[pd.DataFrame, StandardScaler, Dict]`: Processed df, scaler, encoders

---

## 🎓 Learning Resources

### Understanding the Code
1. **Start Here**: `main.py` - See the full pipeline flow
2. **Model Architecture**: `model.py` - Understand the neural network
3. **Training Loop**: `train.py` - Learn the training process
4. **Data Processing**: `dataset.py` - See how data is loaded

### Key Concepts
- **Cross-Attention**: Fuses image and tabular features
- **Mixed Precision**: Speeds up training with FP16
- **Gradient Clipping**: Prevents exploding gradients
- **Cosine Annealing**: Learning rate scheduling
- **Early Stopping**: Prevents overfitting

### External Resources
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Timm Models](https://github.com/rwightman/pytorch-image-models)
- [Albumentations](https://albumentations.ai/)
- [Weights & Biases](https://wandb.ai/)

---

## 🤝 Contributing

### Code Style
- Follow PEP 8
- Use type hints
- Add docstrings to functions
- Keep functions focused and small

### Testing
- Write tests for new features
- Ensure all tests pass before committing
- Aim for >80% code coverage

### Documentation
- Update AGENTS.md for major changes
- Add inline comments for complex logic
- Update TODO.md with new tasks

---

## 📝 Changelog

### Version 2.0 (Latest - 2025-01-03)
- ✅ Fixed all critical bugs in train.py, predict.py, baselines.py, main.py
- ✅ Optimized NUM_WORKERS to be adaptive
- ✅ Added gradient clipping for training stability
- ✅ Fixed scheduler stepping (per-epoch instead of per-batch)
- ✅ Improved error handling and logging
- ✅ Enhanced documentation

### Version 1.0 (2025-11-03)
- Initial implementation
- Basic training pipeline
- Cross-validation support
- Ensemble methods
- Baseline comparisons

---

## 📞 Support

### Getting Help
1. Check this documentation
2. Review error messages and stack traces
3. Check TODO.md for known issues
4. Run tests to verify setup: `pytest -v`

### Reporting Issues
Include:
- Error message and full stack trace
- Python version and OS
- GPU/CPU specifications
- Steps to reproduce

---

## 📄 License

This project is for educational and research purposes.

---

## 🙏 Acknowledgments

- **PyTorch Team** - Deep learning framework
- **Timm** - Pre-trained model library
- **Albumentations** - Image augmentation library
- **CSIRO** - Dataset and competition

---

**Last Updated**: 2025-01-03  
**Version**: 2.0  
**Status**: Production-Ready ✅

