"""
Automated model validation pipeline for biomass prediction.
"""

import os
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')


class ValidationMetrics:
    """Comprehensive validation metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.predictions = []
        self.targets = []
        self.uncertainties = []

    def update(self, preds: torch.Tensor, targets: torch.Tensor,
               uncertainties: Optional[torch.Tensor] = None):
        """Update metrics with new batch."""
        self.predictions.extend(preds.detach().cpu().numpy().flatten())
        self.targets.extend(targets.detach().cpu().numpy().flatten())

        if uncertainties is not None:
            self.uncertainties.extend(uncertainties.detach().cpu().numpy().flatten())

    def compute_metrics(self) -> Dict[str, float]:
        """Compute comprehensive validation metrics."""
        if not self.predictions or not self.targets:
            return {}

        predictions = np.array(self.predictions)
        targets = np.array(self.targets)

        # Basic metrics
        metrics = {
            'r2': r2_score(targets, predictions),
            'mse': mean_squared_error(targets, predictions),
            'rmse': np.sqrt(mean_squared_error(targets, predictions)),
            'mae': np.mean(np.abs(targets - predictions)),
            'mape': np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100,
        }

        # Additional statistical metrics
        residuals = targets - predictions
        metrics.update({
            'residual_mean': np.mean(residuals),
            'residual_std': np.std(residuals),
            'residual_skewness': self._skewness(residuals),
            'residual_kurtosis': self._kurtosis(residuals),
        })

        # Uncertainty metrics (if available)
        if self.uncertainties:
            uncertainties = np.array(self.uncertainties)
            metrics.update({
                'mean_uncertainty': np.mean(uncertainties),
                'uncertainty_std': np.std(uncertainties),
                'prediction_interval_coverage': self._compute_pic(uncertainties),
            })

        return metrics

    def _skewness(self, data: np.ndarray) -> float:
        """Compute skewness."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 3)

    def _kurtosis(self, data: np.ndarray) -> float:
        """Compute kurtosis."""
        mean = np.mean(data)
        std = np.std(data)
        return np.mean(((data - mean) / std) ** 4) - 3

    def _compute_pic(self, uncertainties: np.ndarray, z_score: float = 1.96) -> float:
        """Compute prediction interval coverage."""
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)

        lower_bounds = predictions - z_score * uncertainties
        upper_bounds = predictions + z_score * uncertainties

        coverage = np.mean((targets >= lower_bounds) & (targets <= upper_bounds))
        return coverage


class CrossValidationValidator:
    """Cross-validation based model validation."""

    def __init__(self, model_class: Any, device: torch.device, n_splits: int = 5):
        self.model_class = model_class
        self.device = device
        self.n_splits = n_splits

    def validate_model(self, train_df: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
        """Perform cross-validation validation."""
        from dataset import BiomassDataset
        from utils import get_image_transforms

        # Prepare data
        train_df_pivot = train_df.pivot_table(
            index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            columns='target_name', values='target', aggfunc='first'
        ).reset_index()

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(train_df_pivot)):
            print(f"Validating fold {fold + 1}/{self.n_splits}")

            # Split data
            train_fold = train_df_pivot.iloc[train_idx]
            val_fold = train_df_pivot.iloc[val_idx]

            # Create datasets
            train_transform = get_image_transforms(train=True)
            val_transform = get_image_transforms(train=False)

            train_dataset = BiomassDataset(
                train_fold, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
                ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
                train_transform, is_train=True
            )

            val_dataset = BiomassDataset(
                val_fold, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
                ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
                val_transform, is_train=True
            )

            # Create data loaders
            train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 32),
                                    shuffle=True, num_workers=4)
            val_loader = DataLoader(val_dataset, batch_size=config.get('batch_size', 32),
                                  shuffle=False, num_workers=4)

            # Train model
            model = self._train_fold_model(train_loader, config)

            # Validate model
            fold_metrics = self._validate_fold_model(model, val_loader)
            fold_results.append(fold_metrics)

        # Aggregate results
        aggregated_results = self._aggregate_fold_results(fold_results)

        return {
            'fold_results': fold_results,
            'aggregated_results': aggregated_results,
            'n_folds': self.n_splits
        }

    def _train_fold_model(self, train_loader: DataLoader, config: Dict[str, Any]) -> torch.nn.Module:
        """Train model for one fold."""
        # Create model
        model = self.model_class(**config)
        model = model.to(self.device)

        # Training setup
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.get('learning_rate', 1e-4))
        criterion = torch.nn.MSELoss()

        # Train for specified epochs
        num_epochs = config.get('num_epochs', 10)
        model.train()

        for epoch in range(num_epochs):
            for images, tabular, targets in train_loader:
                images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                outputs = model(images, tabular)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        return model

    def _validate_fold_model(self, model: torch.nn.Module, val_loader: DataLoader) -> Dict[str, float]:
        """Validate model on validation set."""
        model.eval()
        metrics = ValidationMetrics()

        with torch.no_grad():
            for images, tabular, targets in val_loader:
                images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                outputs = model(images, tabular)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                metrics.update(outputs, targets)

        return metrics.compute_metrics()

    def _aggregate_fold_results(self, fold_results: List[Dict[str, float]]) -> Dict[str, Any]:
        """Aggregate results across folds."""
        if not fold_results:
            return {}

        # Convert to DataFrame for easy aggregation
        df = pd.DataFrame(fold_results)

        aggregated = {}
        for col in df.columns:
            values = df[col].values
            aggregated[f'{col}_mean'] = np.mean(values)
            aggregated[f'{col}_std'] = np.std(values)
            aggregated[f'{col}_min'] = np.min(values)
            aggregated[f'{col}_max'] = np.max(values)

        return aggregated


class ModelRobustnessValidator:
    """Test model robustness under various conditions."""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device

    def test_noise_robustness(self, test_loader: DataLoader,
                            noise_levels: List[float] = [0.01, 0.05, 0.1]) -> Dict[str, Any]:
        """Test robustness to input noise."""
        results = {}

        for noise_level in noise_levels:
            print(f"Testing noise robustness with level {noise_level}")

            metrics = ValidationMetrics()
            self.model.eval()

            with torch.no_grad():
                for images, tabular, targets in test_loader:
                    images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                    # Add noise to images
                    noise = torch.randn_like(images) * noise_level
                    noisy_images = images + noise

                    outputs = self.model(noisy_images, tabular)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                    metrics.update(outputs, targets)

            results[f'noise_{noise_level}'] = metrics.compute_metrics()

        return results

    def test_occlusion_robustness(self, test_loader: DataLoader,
                                occlusion_sizes: List[int] = [10, 25, 50]) -> Dict[str, Any]:
        """Test robustness to image occlusions."""
        results = {}

        for occ_size in occlusion_sizes:
            print(f"Testing occlusion robustness with size {occ_size}")

            metrics = ValidationMetrics()
            self.model.eval()

            with torch.no_grad():
                for images, tabular, targets in test_loader:
                    images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                    # Add occlusion to center of images
                    occluded_images = self._add_center_occlusion(images, occ_size)

                    outputs = self.model(occluded_images, tabular)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                    metrics.update(outputs, targets)

            results[f'occlusion_{occ_size}'] = metrics.compute_metrics()

        return results

    def _add_center_occlusion(self, images: torch.Tensor, size: int) -> torch.Tensor:
        """Add center occlusion to images."""
        occluded = images.clone()
        _, _, h, w = images.shape
        center_h, center_w = h // 2, w // 2

        # Create occlusion mask
        y1, y2 = max(0, center_h - size), min(h, center_h + size)
        x1, x2 = max(0, center_w - size), min(w, center_w + size)

        occluded[:, :, y1:y2, x1:x2] = 0  # Black occlusion
        return occluded

    def test_tabular_robustness(self, test_loader: DataLoader,
                               perturbation_levels: List[float] = [0.1, 0.25, 0.5]) -> Dict[str, Any]:
        """Test robustness to tabular feature perturbations."""
        results = {}

        for pert_level in perturbation_levels:
            print(f"Testing tabular robustness with perturbation {pert_level}")

            metrics = ValidationMetrics()
            self.model.eval()

            with torch.no_grad():
                for images, tabular, targets in test_loader:
                    images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                    # Add noise to tabular features
                    noise = torch.randn_like(tabular) * pert_level
                    perturbed_tabular = tabular + noise

                    outputs = self.model(images, perturbed_tabular)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                    metrics.update(outputs, targets)

            results[f'tabular_pert_{pert_level}'] = metrics.compute_metrics()

        return results


class AutomatedValidationPipeline:
    """Complete automated validation pipeline."""

    def __init__(self, device: torch.device):
        self.device = device
        self.results = {}

    def run_full_validation(self, model_class: Any, train_df: pd.DataFrame,
                          test_df: Optional[pd.DataFrame] = None,
                          config: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run complete validation pipeline."""
        if config is None:
            config = {
                'num_tabular_features': 4,
                'num_targets': 5,
                'batch_size': 32,
                'learning_rate': 1e-4,
                'num_epochs': 10
            }

        print("Starting automated validation pipeline...")

        # 1. Cross-validation validation
        print("\n1. Running cross-validation...")
        cv_validator = CrossValidationValidator(model_class, self.device, n_splits=3)
        cv_results = cv_validator.validate_model(train_df, config)
        self.results['cross_validation'] = cv_results

        # 2. Train final model for robustness testing
        print("\n2. Training final model for robustness testing...")
        final_model = self._train_final_model(model_class, train_df, config)

        # 3. Robustness validation
        print("\n3. Testing model robustness...")
        robustness_validator = ModelRobustnessValidator(final_model, self.device)

        # Create test loader
        test_loader = self._create_test_loader(train_df, config)

        # Test different robustness aspects
        noise_results = robustness_validator.test_noise_robustness(test_loader)
        occlusion_results = robustness_validator.test_occlusion_robustness(test_loader)
        tabular_results = robustness_validator.test_tabular_robustness(test_loader)

        self.results['robustness'] = {
            'noise_robustness': noise_results,
            'occlusion_robustness': occlusion_results,
            'tabular_robustness': tabular_results
        }

        # 4. Generate validation report
        print("\n4. Generating validation report...")
        report = self._generate_validation_report()

        return {
            'results': self.results,
            'report': report,
            'recommendations': self._generate_recommendations()
        }

    def _train_final_model(self, model_class: Any, train_df: pd.DataFrame,
                          config: Dict[str, Any]) -> torch.nn.Module:
        """Train final model for validation."""
        from dataset import BiomassDataset
        from utils import get_image_transforms
        from torch.utils.data import DataLoader

        # Prepare data
        train_df_pivot = train_df.pivot_table(
            index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            columns='target_name', values='target', aggfunc='first'
        ).reset_index()

        # Create dataset
        train_transform = get_image_transforms(train=True)
        train_dataset = BiomassDataset(
            train_df_pivot, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
            train_transform, is_train=True
        )

        train_loader = DataLoader(train_dataset, batch_size=config.get('batch_size', 32),
                                shuffle=True, num_workers=4)

        # Train model
        model = model_class(**{k: v for k, v in config.items()
                             if k in ['num_tabular_features', 'num_targets']})
        model = model.to(self.device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=config.get('learning_rate', 1e-4))
        criterion = torch.nn.MSELoss()

        model.train()
        for epoch in range(config.get('num_epochs', 10)):
            for images, tabular, targets in train_loader:
                images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                outputs = model(images, tabular)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]

                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

        return model

    def _create_test_loader(self, train_df: pd.DataFrame, config: Dict[str, Any]) -> DataLoader:
        """Create test data loader."""
        from dataset import BiomassDataset
        from utils import get_image_transforms

        # Use subset of training data for testing
        test_df = train_df.head(min(1000, len(train_df)))

        test_transform = get_image_transforms(train=False)
        test_dataset = BiomassDataset(
            test_df, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
            ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
            test_transform, is_train=True
        )

        test_loader = DataLoader(test_dataset, batch_size=config.get('batch_size', 32),
                               shuffle=False, num_workers=4)

        return test_loader

    def _generate_validation_report(self) -> str:
        """Generate comprehensive validation report."""
        report = "# Automated Model Validation Report\n\n"

        # Cross-validation results
        cv_results = self.results.get('cross_validation', {})
        if cv_results:
            report += "## Cross-Validation Results\n\n"
            agg_results = cv_results.get('aggregated_results', {})

            report += f"- **Number of folds**: {cv_results.get('n_folds', 'N/A')}\n"
            report += f"- **Mean R²**: {agg_results.get('r2_mean', 'N/A'):.4f} ± {agg_results.get('r2_std', 'N/A'):.4f}\n"
            report += f"- **Mean MSE**: {agg_results.get('mse_mean', 'N/A'):.4f} ± {agg_results.get('mse_std', 'N/A'):.4f}\n\n"

        # Robustness results
        robustness = self.results.get('robustness', {})
        if robustness:
            report += "## Robustness Testing\n\n"

            for test_type, results in robustness.items():
                report += f"### {test_type.replace('_', ' ').title()}\n\n"
                for condition, metrics in results.items():
                    r2 = metrics.get('r2', 'N/A')
                    report += f"- **{condition}**: R² = {r2:.4f}\n"
                report += "\n"

        return report

    def _generate_recommendations(self) -> List[str]:
        """Generate validation-based recommendations."""
        recommendations = []

        # Check cross-validation stability
        cv_results = self.results.get('cross_validation', {})
        if cv_results:
            agg_results = cv_results.get('aggregated_results', {})
            r2_std = agg_results.get('r2_std', 0)

            if r2_std > 0.1:
                recommendations.append("High cross-validation variance detected. Consider model regularization or more data.")
            else:
                recommendations.append("Cross-validation results are stable. Model shows good generalization.")

        # Check robustness
        robustness = self.results.get('robustness', {})
        if robustness:
            noise_results = robustness.get('noise_robustness', {})
            if noise_results:
                base_r2 = list(noise_results.values())[0].get('r2', 1.0)  # First result as baseline
                for condition, metrics in list(noise_results.items())[1:]:  # Skip first (baseline)
                    r2_drop = base_r2 - metrics.get('r2', 0)
                    if r2_drop > 0.1:
                        recommendations.append(f"Model shows sensitivity to noise ({condition}). Consider data augmentation.")

        return recommendations


def run_validation_pipeline(model_class: Any, train_df: pd.DataFrame,
                          device: torch.device, output_dir: str = "validation_results") -> Dict[str, Any]:
    """Run complete validation pipeline and save results."""
    os.makedirs(output_dir, exist_ok=True)

    # Initialize pipeline
    pipeline = AutomatedValidationPipeline(device)

    # Run validation
    results = pipeline.run_full_validation(model_class, train_df)

    # Save results
    import json
    with open(os.path.join(output_dir, "validation_results.json"), 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        json_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                json_results[key] = {}
                for k, v in value.items():
                    if isinstance(v, dict):
                        json_results[key][k] = {kk: (vv.item() if hasattr(vv, 'item') else vv)
                                              for kk, vv in v.items()}
                    else:
                        json_results[key][k] = v.item() if hasattr(v, 'item') else v
            else:
                json_results[key] = value
        json.dump(json_results, f, indent=2)

    # Save report
    with open(os.path.join(output_dir, "validation_report.md"), 'w') as f:
        f.write(results['report'])

    print(f"Validation results saved to {output_dir}")
    return results


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        # Load data
        train_df = pd.read_csv('train.csv')

        # Run validation pipeline
        from model import BiomassModel
        results = run_validation_pipeline(BiomassModel, train_df, device)

        print("Validation pipeline completed!")
        print(f"Cross-validation R²: {results['results']['cross_validation']['aggregated_results'].get('r2_mean', 'N/A'):.4f}")

    except FileNotFoundError:
        print("Train data not found. Please ensure train.csv exists.")
    except Exception as e:
        print(f"Validation failed: {e}")