"""
Model interpretation using SHAP for biomass prediction.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import torch
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from model import BiomassModel
from dataset import BiomassDataset
from torch.utils.data import DataLoader


class ModelInterpreter:
    """SHAP-based model interpretation for biomass prediction."""

    def __init__(self, model: torch.nn.Module, background_data: pd.DataFrame,
                 device: torch.device):
        """
        Initialize model interpreter.

        Args:
            model: Trained PyTorch model
            background_data: Background dataset for SHAP
            device: Device to run computations on
        """
        self.model = model
        self.device = device
        self.background_data = background_data

        # Prepare background data
        self.background_features, self.scaler, self.encoders = self._prepare_background_data()

        # Initialize SHAP explainer
        self.explainer = None
        self._setup_explainer()

    def _prepare_background_data(self) -> tuple:
        """Prepare background data for SHAP."""
        # Use a subset of data for background (SHAP recommendation: 50-200 samples)
        background_subset = self.background_data.head(min(100, len(self.background_data)))

        # Prepare features
        background_processed, scaler, encoders = prepare_tabular_features(
            background_subset, CATEGORICAL_FEATURES, TABULAR_FEATURES, fit_scaler=True
        )

        # Convert to numpy for SHAP
        feature_cols = TABULAR_FEATURES + CATEGORICAL_FEATURES
        background_features = background_processed[feature_cols].values.astype(np.float32)

        return background_features, scaler, encoders

    def _setup_explainer(self):
        """Setup SHAP explainer."""
        try:
            # Create a wrapper function for the model
            def model_wrapper(tabular_data):
                """Wrapper function for SHAP to work with PyTorch model."""
                # Convert to tensor
                tabular_tensor = torch.FloatTensor(tabular_data).to(self.device)

                # Create dummy image data (mean image for interpretation)
                batch_size = tabular_data.shape[0]
                dummy_images = torch.zeros(batch_size, 3, 224, 224).to(self.device)

                # Get model predictions
                self.model.eval()
                with torch.no_grad():
                    outputs = self.model(dummy_images, tabular_tensor)

                # Return as numpy for SHAP
                return outputs.cpu().numpy()

            # Create SHAP explainer
            self.explainer = shap.KernelExplainer(
                model_wrapper,
                self.background_features,
                feature_names=TABULAR_FEATURES + CATEGORICAL_FEATURES
            )

        except Exception as e:
            print(f"Failed to setup SHAP explainer: {e}")
            self.explainer = None

    def explain_prediction(self, instance_data: pd.DataFrame,
                          max_evals: int = 100) -> Optional[Dict[str, Any]]:
        """
        Explain a single prediction.

        Args:
            instance_data: Single instance to explain
            max_evals: Maximum evaluations for SHAP

        Returns:
            Dictionary with SHAP values and explanation
        """
        if self.explainer is None:
            return None

        try:
            # Prepare instance data
            instance_processed, _, _ = prepare_tabular_features(
                instance_data, CATEGORICAL_FEATURES, TABULAR_FEATURES,
                fit_scaler=False, scaler=self.scaler, encoders=self.encoders
            )

            feature_cols = TABULAR_FEATURES + CATEGORICAL_FEATURES
            instance_features = instance_processed[feature_cols].values.astype(np.float32)

            # Get SHAP values
            shap_values = self.explainer.shap_values(
                instance_features,
                max_evals=max_evals
            )

            # Get prediction
            with torch.no_grad():
                dummy_images = torch.zeros(1, 3, 224, 224).to(self.device)
                tabular_tensor = torch.FloatTensor(instance_features).to(self.device)
                prediction = self.model(dummy_images, tabular_tensor).cpu().numpy()

            return {
                'shap_values': shap_values,
                'prediction': prediction,
                'feature_values': instance_features[0],
                'feature_names': feature_cols
            }

        except Exception as e:
            print(f"Failed to explain prediction: {e}")
            return None

    def explain_multiple_predictions(self, test_data: pd.DataFrame,
                                   max_samples: int = 50) -> Optional[Dict[str, Any]]:
        """
        Explain multiple predictions for global feature importance.

        Args:
            test_data: Test dataset
            max_samples: Maximum samples to explain

        Returns:
            Dictionary with global SHAP explanations
        """
        if self.explainer is None:
            return None

        try:
            # Sample data for efficiency
            sample_data = test_data.head(min(max_samples, len(test_data)))

            # Prepare data
            sample_processed, _, _ = prepare_tabular_features(
                sample_data, CATEGORICAL_FEATURES, TABULAR_FEATURES,
                fit_scaler=False, scaler=self.scaler, encoders=self.encoders
            )

            feature_cols = TABULAR_FEATURES + CATEGORICAL_FEATURES
            sample_features = sample_processed[feature_cols].values.astype(np.float32)

            # Get SHAP values for all samples
            shap_values = self.explainer.shap_values(
                sample_features,
                max_evals=min(500, len(sample_features) * 10)
            )

            return {
                'shap_values': shap_values,
                'feature_values': sample_features,
                'feature_names': feature_cols,
                'sample_size': len(sample_features)
            }

        except Exception as e:
            print(f"Failed to explain multiple predictions: {e}")
            return None

    def plot_feature_importance(self, global_shap: Dict[str, Any],
                               save_path: str = "interpretation_plots") -> None:
        """Plot global feature importance."""
        if global_shap is None:
            return

        os.makedirs(save_path, exist_ok=True)

        try:
            # Calculate mean absolute SHAP values
            shap_values = np.array(global_shap['shap_values'])
            if len(shap_values.shape) == 3:  # Multi-output case
                shap_values = np.mean(shap_values, axis=0)  # Average across outputs

            mean_shap = np.abs(shap_values).mean(axis=0)

            # Create feature importance plot
            plt.figure(figsize=(10, 6))
            feature_names = global_shap['feature_names']
            sorted_idx = np.argsort(mean_shap)[::-1]

            plt.barh(range(len(feature_names)), mean_shap[sorted_idx])
            plt.yticks(range(len(feature_names)), [feature_names[i] for i in sorted_idx])
            plt.xlabel('Mean |SHAP Value|')
            plt.title('Global Feature Importance')
            plt.tight_layout()
            plt.savefig(f"{save_path}/global_feature_importance.png", dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Failed to plot feature importance: {e}")

    def plot_individual_explanation(self, explanation: Dict[str, Any],
                                  save_path: str = "interpretation_plots") -> None:
        """Plot individual prediction explanation."""
        if explanation is None:
            return

        os.makedirs(save_path, exist_ok=True)

        try:
            shap_values = explanation['shap_values']
            feature_names = explanation['feature_names']
            feature_values = explanation['feature_values']

            # Handle multi-output case
            if len(shap_values.shape) == 2 and len(TARGET_COLS) > 1:
                # Average across targets for visualization
                shap_values = np.mean(shap_values, axis=0)

            plt.figure(figsize=(10, 6))
            plt.barh(range(len(feature_names)), shap_values)
            plt.yticks(range(len(feature_names)), feature_names)
            plt.xlabel('SHAP Value')
            plt.title('Feature Contributions to Prediction')
            plt.tight_layout()
            plt.savefig(f"{save_path}/individual_explanation.png", dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Failed to plot individual explanation: {e}")

    def analyze_feature_interactions(self, global_shap: Dict[str, Any],
                                   feature1: str, feature2: str,
                                   save_path: str = "interpretation_plots") -> None:
        """Analyze interaction between two features."""
        if global_shap is None:
            return

        try:
            feature_names = global_shap['feature_names']
            if feature1 not in feature_names or feature2 not in feature_names:
                print(f"Features {feature1} or {feature2} not found")
                return

            idx1 = feature_names.index(feature1)
            idx2 = feature_names.index(feature2)

            feature_values = global_shap['feature_values']
            shap_values = global_shap['shap_values']

            # Create interaction plot
            plt.figure(figsize=(8, 6))
            plt.scatter(feature_values[:, idx1], feature_values[:, idx2],
                       c=np.abs(shap_values[:, idx1]), cmap='viridis', alpha=0.6)
            plt.xlabel(feature1)
            plt.ylabel(feature2)
            plt.title(f'Feature Interaction: {feature1} vs {feature2}')
            plt.colorbar(label='|SHAP Value|')
            plt.tight_layout()
            plt.savefig(f"{save_path}/feature_interaction_{feature1}_{feature2}.png",
                       dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Failed to analyze feature interactions: {e}")


def create_model_interpreter(model_path: str, background_data: pd.DataFrame,
                           device: torch.device) -> Optional[ModelInterpreter]:
    """Create a model interpreter from saved model."""
    try:
        # Load model
        model = BiomassModel(num_tabular_features=len(TABULAR_FEATURES + CATEGORICAL_FEATURES),
                           num_targets=len(TARGET_COLS))

        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(device)
        model.eval()

        # Create interpreter
        interpreter = ModelInterpreter(model, background_data, device)

        return interpreter

    except Exception as e:
        print(f"Failed to create model interpreter: {e}")
        return None


def run_complete_interpretation(model_path: str, train_data: pd.DataFrame,
                              test_data: Optional[pd.DataFrame] = None,
                              save_path: str = "interpretation_results") -> Dict[str, Any]:
    """Run complete model interpretation pipeline."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create interpreter
    interpreter = create_model_interpreter(model_path, train_data, device)
    if interpreter is None:
        return {}

    results = {}

    # Global feature importance
    print("Computing global feature importance...")
    if test_data is not None:
        global_shap = interpreter.explain_multiple_predictions(test_data)
        if global_shap:
            interpreter.plot_feature_importance(global_shap, save_path)
            results['global_shap'] = global_shap

    # Individual explanations (sample a few)
    print("Computing individual explanations...")
    sample_instances = train_data.head(5)
    individual_explanations = []

    for i, (_, instance) in enumerate(sample_instances.iterrows()):
        instance_df = pd.DataFrame([instance])
        explanation = interpreter.explain_prediction(instance_df)
        if explanation:
            interpreter.plot_individual_explanation(explanation,
                                                 f"{save_path}/instance_{i}")
            individual_explanations.append(explanation)

    results['individual_explanations'] = individual_explanations

    # Feature interactions
    print("Analyzing feature interactions...")
    if 'Pre_GSHH_NDVI' in interpreter.explainer.feature_names and 'Height_Ave_cm' in interpreter.explainer.feature_names:
        interpreter.analyze_feature_interactions(
            global_shap, 'Pre_GSHH_NDVI', 'Height_Ave_cm', save_path
        )

    print(f"Interpretation results saved to {save_path}")
    return results


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load data
    train_df = pd.read_csv(TRAIN_CSV)
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Assume we have a trained model
    model_path = "best_model_fold_0.pth"  # This would need to exist

    if os.path.exists(model_path):
        results = run_complete_interpretation(model_path, train_df)
        print("Model interpretation completed!")
    else:
        print(f"Model file {model_path} not found. Please train a model first.")