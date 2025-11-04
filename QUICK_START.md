# BIO Project - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Verify Setup
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

### Step 3: Run Tests (Optional but Recommended)
```bash
python tests.py
```

### Step 4: Run the Full Pipeline
```bash
python main.py
```

---

## 📁 What You Need

### Required Files
- ✅ `train.csv` - Training data with targets
- ✅ `test.csv` - Test data for predictions
- ✅ `sample_submission.csv` - Submission format template
- ✅ `train/` folder - Training images
- ✅ `test/` folder - Test images (if available)

### File Locations
All files should be in: `C:\Users\deepa\Documents\BIO\`

Update `config.py` if your path is different:
```python
DATA_DIR = 'your/path/here'
```

---

## 🎯 Common Tasks

### Train a Model
```bash
python train.py
```
**Output**: `best_model_fold_*.pth` checkpoint files

### Make Predictions
```bash
python predict.py
```
**Output**: `submission.csv` file

### Run Baselines
```python
from baselines import generate_baseline_report
import pandas as pd

train_df = pd.read_csv('train.csv')
# Pivot to wide format
train_df = train_df.pivot_table(
    index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
    columns='target_name', values='target', aggfunc='first'
).reset_index()

results = generate_baseline_report(train_df)
```

### Tune Hyperparameters
```python
from utils import tune_hyperparameters, objective_function

best_params = tune_hyperparameters(objective_function, n_trials=20)
print(best_params)
```

---

## ⚙️ Configuration

### Quick Config Changes

**Faster Training (Lower Quality)**
```python
# config.py
NUM_EPOCHS = 10
BATCH_SIZE = 128
USE_ENSEMBLE = False
```

**Better Quality (Slower)**
```python
# config.py
NUM_EPOCHS = 50
BATCH_SIZE = 32
USE_ENSEMBLE = True
NUM_MODELS_ENSEMBLE = 5
```

**CPU-Only Mode**
```python
# config.py
DEVICE = 'cpu'
BATCH_SIZE = 16
NUM_WORKERS = 2
```

---

## 🐛 Troubleshooting

### Error: "CUDA out of memory"
**Solution**: Reduce batch size
```python
BATCH_SIZE = 32  # or 16
```

### Error: "No module named 'timm'"
**Solution**: Install missing package
```bash
pip install timm
```

### Error: "FileNotFoundError: train.csv"
**Solution**: Check DATA_DIR in config.py
```python
DATA_DIR = 'C:/Users/deepa/Documents/BIO'  # Update this
```

### Error: "No checkpoint found"
**Solution**: Train first
```bash
python train.py
```

---

## 📊 Expected Results

### Training Time
- **3-fold CV**: ~2-3 hours (GPU) or ~8-12 hours (CPU)
- **Single fold**: ~40-60 minutes (GPU)

### Performance
- **Cross-Validation R²**: 0.75 - 0.85
- **Individual targets**: Varies by target type

### Output Files
- `best_model_fold_0_model_0.pth` - Model checkpoint
- `submission.csv` - Predictions for test set
- `baseline_comparison.csv` - Baseline model results (if run)

---

## 🔍 Monitoring Training

### Console Output
```
Fold 1/3
Epoch 1/20, Train Loss: 0.1234, Val Loss: 0.1456, Val R²: 0.7890
Epoch 2/20, Train Loss: 0.1123, Val Loss: 0.1345, Val R²: 0.8012
...
Early stopping at epoch 15
Model 1 best R²: 0.8234
```

### What to Watch
- ✅ **Train Loss** should decrease
- ✅ **Val Loss** should decrease
- ✅ **Val R²** should increase
- ⚠️ **Early stopping** is normal (prevents overfitting)

---

## 📈 Improving Results

### 1. More Training
```python
NUM_EPOCHS = 50
PATIENCE = 15
```

### 2. Better Augmentation
```python
# In utils.py, modify get_image_transforms()
# Add more augmentations
```

### 3. Ensemble Models
```python
USE_ENSEMBLE = True
NUM_MODELS_ENSEMBLE = 5
```

### 4. Test-Time Augmentation
```python
USE_TTA = True
TTA_TRANSFORMS = 10
```

### 5. Hyperparameter Tuning
```bash
python -c "from utils import tune_hyperparameters, objective_function; tune_hyperparameters(objective_function, n_trials=50)"
```

---

## 📚 Documentation

- **AGENTS.md** - Complete project documentation
- **FIXES_SUMMARY.md** - All bug fixes and optimizations
- **TODO.md** - Development roadmap
- **requirements.txt** - Python dependencies

---

## 🎓 Learning Path

### Beginner
1. Run `python main.py`
2. Understand the console output
3. Check `submission.csv`

### Intermediate
1. Modify `config.py` parameters
2. Run `python train.py` separately
3. Experiment with different backbones

### Advanced
1. Modify model architecture in `model.py`
2. Add custom augmentations in `utils.py`
3. Implement new ensemble strategies
4. Tune hyperparameters with Optuna

---

## ✅ Checklist

Before running:
- [ ] Dependencies installed
- [ ] Data files in correct location
- [ ] Config.py paths updated
- [ ] GPU available (optional but recommended)

After running:
- [ ] Training completed without errors
- [ ] Checkpoint files created
- [ ] submission.csv generated
- [ ] Submission format validated

---

## 🆘 Getting Help

1. **Check error message** - Most errors are self-explanatory
2. **Read AGENTS.md** - Comprehensive documentation
3. **Review FIXES_SUMMARY.md** - Known issues and solutions
4. **Run tests** - `python tests.py` to verify setup

---

## 🎯 Next Steps

After successful run:
1. ✅ Check submission.csv
2. ✅ Review model performance
3. ✅ Try different configurations
4. ✅ Experiment with ensembles
5. ✅ Tune hyperparameters

---

**Happy Training! 🚀**

For detailed documentation, see **AGENTS.md**
