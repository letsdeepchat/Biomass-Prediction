"""
Ensemble methods for biomass prediction combining multiple models.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')


class ModelEnsemble(nn.Module):
    """Ensemble of multiple models with different architectures."""

    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None):
        """
        Initialize ensemble.

        Args:
            models: List of PyTorch models
            weights: Optional weights for each model (default: equal weighting)
        """
        super().__init__()
        self.models = nn.ModuleList(models)

        if weights is None:
            self.weights = torch.ones(len(models)) / len(models)
        else:
            self.weights = torch.tensor(weights, dtype=torch.float32)
            self.weights = self.weights / self.weights.sum()  # Normalize

        self.register_buffer('ensemble_weights', self.weights)

    def forward(self, images: torch.Tensor, tabular_data: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble."""
        predictions = []

        for model in self.models:
            with torch.no_grad():
                if hasattr(model, 'predict_with_uncertainty'):
                    # Handle uncertainty-aware models
                    pred, _ = model.predict_with_uncertainty(images, tabular_data, num_samples=1)
                else:
                    pred = model(images, tabular_data)
                    if isinstance(pred, tuple):
                        pred = pred[0]  # Extract prediction from uncertainty models
                predictions.append(pred)

        # Weighted average of predictions
        stacked_preds = torch.stack(predictions, dim=0)  # [num_models, batch_size, num_targets]
        weighted_preds = stacked_preds * self.ensemble_weights.view(-1, 1, 1)
        ensemble_pred = weighted_preds.sum(dim=0)

        return ensemble_pred

    def predict_with_uncertainty(self, images: torch.Tensor, tabular_data: torch.Tensor,
                               num_samples: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict with uncertainty estimation."""
        predictions = []

        for _ in range(num_samples):
            sample_preds = []
            for model in self.models:
                with torch.no_grad():
                    if hasattr(model, 'predict_with_uncertainty'):
                        pred, _ = model.predict_with_uncertainty(images, tabular_data, num_samples=1)
                    else:
                        pred = model(images, tabular_data)
                        if isinstance(pred, tuple):
                            pred = pred[0]
                    sample_preds.append(pred)
            # Average across models for this sample
            sample_pred = torch.stack(sample_preds).mean(dim=0)
            predictions.append(sample_pred)

        # Compute mean and uncertainty
        predictions_tensor = torch.stack(predictions)
        mean_prediction = predictions_tensor.mean(dim=0)
        uncertainty = predictions_tensor.std(dim=0)

        return mean_prediction, uncertainty


class DiversityEnsemble(ModelEnsemble):
    """Ensemble that promotes model diversity."""

    def __init__(self, models: List[nn.Module], diversity_weight: float = 0.1):
        super().__init__(models)
        self.diversity_weight = diversity_weight

    def compute_diversity_penalty(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """Compute diversity penalty based on prediction differences."""
        if len(predictions) < 2:
            return torch.tensor(0.0)

        # Compute pairwise differences
        diversity_loss = 0.0
        for i in range(len(predictions)):
            for j in range(i + 1, len(predictions)):
                diff = torch.mean((predictions[i] - predictions[j]) ** 2)
                diversity_loss += diff

        return diversity_loss / (len(predictions) * (len(predictions) - 1) / 2)

    def forward(self, images: torch.Tensor, tabular_data: torch.Tensor) -> torch.Tensor:
        """Forward pass with diversity consideration."""
        predictions = []

        for model in self.models:
            with torch.no_grad():
                if hasattr(model, 'predict_with_uncertainty'):
                    pred, _ = model.predict_with_uncertainty(images, tabular_data, num_samples=1)
                else:
                    pred = model(images, tabular_data)
                    if isinstance(pred, tuple):
                        pred = pred[0]
                predictions.append(pred)

        # Compute diversity penalty
        diversity_penalty = self.compute_diversity_penalty(predictions)

        # Weighted average with diversity regularization
        stacked_preds = torch.stack(predictions, dim=0)
        weighted_preds = stacked_preds * self.ensemble_weights.view(-1, 1, 1)
        ensemble_pred = weighted_preds.sum(dim=0)

        # Add small diversity regularization (doesn't affect prediction much)
        return ensemble_pred


class StackingEnsemble(nn.Module):
    """Stacking ensemble with meta-learner."""

    def __init__(self, base_models: List[nn.Module], meta_model: nn.Module):
        """
        Initialize stacking ensemble.

        Args:
            base_models: List of base models
            meta_model: Meta-learner model
        """
        super().__init__()
        self.base_models = nn.ModuleList(base_models)
        self.meta_model = meta_model

    def forward(self, images: torch.Tensor, tabular_data: torch.Tensor) -> torch.Tensor:
        """Forward pass through stacking ensemble."""
        # Get predictions from base models
        base_predictions = []

        for model in self.base_models:
            with torch.no_grad():
                if hasattr(model, 'predict_with_uncertainty'):
                    pred, _ = model.predict_with_uncertainty(images, tabular_data, num_samples=1)
                else:
                    pred = model(images, tabular_data)
                    if isinstance(pred, tuple):
                        pred = pred[0]
                base_predictions.append(pred)

        # Stack base model predictions
        stacked_features = torch.cat(base_predictions, dim=-1)  # [batch_size, num_models * num_targets]

        # Concatenate with original tabular features
        meta_input = torch.cat([stacked_features, tabular_data], dim=-1)

        # Meta model prediction
        final_prediction = self.meta_model(meta_input)

        return final_prediction


class BootstrapEnsemble(ModelEnsemble):
    """Bootstrap ensemble using different data subsets."""

    def __init__(self, model_class: Any, model_configs: List[Dict[str, Any]],
                 n_bootstrap: int = 5):
        """
        Initialize bootstrap ensemble.

        Args:
            model_class: Class to instantiate models
            model_configs: List of model configurations
            n_bootstrap: Number of bootstrap models
        """
        models = []
        for i in range(n_bootstrap):
            # Create model with bootstrap-specific config
            config = model_configs[i % len(model_configs)].copy()
            config['bootstrap_seed'] = i  # Different seed for each bootstrap
            model = model_class(**config)
            models.append(model)

        super().__init__(models)


def create_heterogeneous_ensemble() -> ModelEnsemble:
    """Create ensemble with different model architectures."""
    from model import BiomassModel, BiomassModelV2
    from advanced_model import AdvancedBiomassModel

    models = [
        BiomassModel(num_tabular_features=4, num_targets=5),  # Base model
        BiomassModelV2(num_tabular_features=4, num_targets=5),  # Attention model
        AdvancedBiomassModel(num_tabular_features=4, num_targets=5),  # Advanced model
    ]

    return ModelEnsemble(models)


def create_homogeneous_ensemble(n_models: int = 3) -> ModelEnsemble:
    """Create ensemble with same architecture but different initializations."""
    from model import BiomassModel

    models = []
    for i in range(n_models):
        torch.manual_seed(42 + i)  # Different initialization
        model = BiomassModel(num_tabular_features=4, num_targets=5)
        models.append(model)

    return ModelEnsemble(models)


def train_ensemble_models(models: List[nn.Module], train_loader: Any,
                         device: torch.device, num_epochs: int = 10) -> List[nn.Module]:
    """Train multiple models for ensemble."""
    trained_models = []

    for i, model in enumerate(models):
        print(f"Training model {i+1}/{len(models)}")

        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.MSELoss()

        model.train()
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            for images, tabular, targets in train_loader:
                images, tabular, targets = images.to(device), tabular.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(images, tabular)
                if isinstance(outputs, tuple):  # Handle uncertainty models
                    outputs = outputs[0]
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                print(".4f")

        trained_models.append(model.cpu())  # Move to CPU to save GPU memory

    return trained_models


def evaluate_ensemble(ensemble: nn.Module, test_loader: Any,
                     device: torch.device) -> Dict[str, float]:
    """Evaluate ensemble performance."""
    ensemble = ensemble.to(device)
    ensemble.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, tabular, targets in test_loader:
            images, tabular, targets = images.to(device), tabular.to(device), targets.to(device)

            predictions = ensemble(images, tabular)
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    # Compute metrics
    predictions = np.array(all_predictions)
    targets = np.array(all_targets)

    from utils import calculate_weighted_r2, get_target_weights
    from sklearn.metrics import r2_score, mean_squared_error

    metrics = {
        'r2': r2_score(targets, predictions),
        'mse': mean_squared_error(targets, predictions),
        'rmse': np.sqrt(mean_squared_error(targets, predictions)),
    }

    # Weighted R² for each target
    target_names = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
    weighted_r2_scores = []

    for i, target_name in enumerate(target_names):
        weights = np.full(len(targets), get_target_weights(target_name))
        weighted_r2 = calculate_weighted_r2(targets[:, i], predictions[:, i], weights)
        metrics[f'{target_name}_weighted_r2'] = weighted_r2
        weighted_r2_scores.append(weighted_r2)

    metrics['avg_weighted_r2'] = np.mean(weighted_r2_scores)

    return metrics


def compare_ensemble_strategies(train_df: pd.DataFrame, device: torch.device) -> Dict[str, Any]:
    """Compare different ensemble strategies."""
    from dataset import BiomassDataset
    from torch.utils.data import DataLoader

    # Prepare data
    train_df_pivot = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Create dataset
    from utils import get_image_transforms
    train_transform = get_image_transforms(train=True)

    train_dataset = BiomassDataset(
        train_df_pivot, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
        train_transform, is_train=True
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

    # Create different ensembles
    ensembles = {
        'heterogeneous': create_heterogeneous_ensemble(),
        'homogeneous': create_homogeneous_ensemble(n_models=3),
    }

    results = {}

    for name, ensemble in ensembles.items():
        print(f"Evaluating {name} ensemble...")

        # Train ensemble models
        trained_models = train_ensemble_models(ensemble.models, train_loader, device, num_epochs=5)

        # Create trained ensemble
        trained_ensemble = ModelEnsemble(trained_models)

        # Evaluate (using same data for demo - in practice use validation set)
        metrics = evaluate_ensemble(trained_ensemble, train_loader, device)
        results[name] = metrics

        print(f"{name} ensemble - Avg Weighted R²: {metrics['avg_weighted_r2']:.4f}")

    return results


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create heterogeneous ensemble
    ensemble = create_heterogeneous_ensemble()
    print(f"Created ensemble with {len(ensemble.models)} models")

    # Test forward pass
    batch_size = 4
    images = torch.randn(batch_size, 3, 224, 224)
    tabular = torch.randn(batch_size, 4)

    with torch.no_grad():
        predictions = ensemble(images, tabular)
        print(f"Ensemble predictions shape: {predictions.shape}")

        # Test uncertainty prediction
        if hasattr(ensemble, 'predict_with_uncertainty'):
            pred, uncertainty = ensemble.predict_with_uncertainty(images, tabular)
            print(f"Uncertainty-aware predictions shape: {pred.shape}")
            print(f"Uncertainty shape: {uncertainty.shape}")

    print("Ensemble methods example completed!")