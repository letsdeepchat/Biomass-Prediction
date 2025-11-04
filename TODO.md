# TODO: Enhance Biomass Prediction Project to 100/100 Rating

## Overview
Implement advanced features to address critique weaknesses: better model architecture, training methodology, and robustness.

## Steps

### 1. Update requirements.txt
- Add dependencies: optuna, wandb, pytest

### 2. Update config.py
- Add hyperparameters for tuning (e.g., learning rates, dropout, backbone choices)
- Add settings for weighted loss, scheduling, ensembling, TTA

### 3. Update utils.py
- Implement hyperparameter tuning with Optuna
- Add weighted MSE loss function
- Add other helpers for ensembling and TTA

### 4. Update model.py
- Implement cross-attention fusion for image-tabular features
- Add support for ensemble models (e.g., average predictions from multiple architectures)

### 5. Update dataset.py
- Add support for test-time augmentation (TTA) in data loading

### 6. Update train.py
- Integrate weighted loss
- Add cosine annealing scheduler
- Implement ensembling (train multiple models, average predictions)
- Add test-time augmentation during validation
- Integrate WandB logging for experiment tracking

### 7. Update main.py
- Add error handling for data loading and training
- Integrate hyperparameter tuning and new training features
- Add baseline comparisons

### 8. Update predict.py
- Add test-time augmentation for predictions
- Add error handling for inference

### 9. Create tests.py
- Add unit tests for dataset loading, model forward passes, and utility functions

### 10. Create baselines.py
- Implement simple baseline models (e.g., tabular-only, image-only) for comparison

### 11. Run Tests and Training
- Execute unit tests
- Run hyperparameter tuning
- Train with new features and evaluate metrics
- Generate performance report

## Progress Tracking
- [ ] Step 1: Update requirements.txt
- [ ] Step 2: Update config.py
- [ ] Step 3: Update utils.py
- [ ] Step 4: Update model.py
- [ ] Step 5: Update dataset.py
- [ ] Step 6: Update train.py
- [ ] Step 7: Update main.py
- [ ] Step 8: Update predict.py
- [ ] Step 9: Create tests.py
- [ ] Step 10: Create baselines.py
- [ ] Step 11: Run Tests and Training
