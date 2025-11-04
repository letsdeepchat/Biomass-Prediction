"""
Model registry and versioning system for biomass prediction models.
"""

import os
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')


@dataclass
class ModelMetadata:
    """Metadata for a registered model."""
    model_name: str
    version: str
    model_type: str
    framework: str = "pytorch"
    created_at: str = ""
    updated_at: str = ""
    description: str = ""
    tags: List[str] = None
    metrics: Dict[str, float] = None
    parameters: Dict[str, Any] = None
    dataset_info: Dict[str, Any] = None
    training_config: Dict[str, Any] = None
    model_hash: str = ""
    file_path: str = ""
    status: str = "active"  # active, deprecated, archived

    def __post_init__(self):
        if self.created_at == "":
            self.created_at = datetime.now().isoformat()
        if self.updated_at == "":
            self.updated_at = self.created_at
        if self.tags is None:
            self.tags = []
        if self.metrics is None:
            self.metrics = {}
        if self.parameters is None:
            self.parameters = {}
        if self.dataset_info is None:
            self.dataset_info = {}
        if self.training_config is None:
            self.training_config = {}


class ModelRegistry:
    """Registry for managing model versions and metadata."""

    def __init__(self, registry_path: str = "model_registry"):
        """
        Initialize model registry.

        Args:
            registry_path: Path to store registry data
        """
        self.registry_path = registry_path
        self.models_dir = os.path.join(registry_path, "models")
        self.metadata_file = os.path.join(registry_path, "metadata.json")

        # Create directories
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.metadata_file), exist_ok=True)

        # Load existing metadata
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict[str, Dict[str, ModelMetadata]]:
        """Load metadata from disk."""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r') as f:
                    data = json.load(f)
                    # Convert dicts back to ModelMetadata objects
                    metadata = {}
                    for model_name, versions in data.items():
                        metadata[model_name] = {}
                        for version, meta_dict in versions.items():
                            metadata[model_name][version] = ModelMetadata(**meta_dict)
                    return metadata
            except Exception as e:
                print(f"Error loading metadata: {e}")
                return {}
        return {}

    def _save_metadata(self) -> None:
        """Save metadata to disk."""
        # Convert ModelMetadata objects to dicts
        data = {}
        for model_name, versions in self.metadata.items():
            data[model_name] = {}
            for version, meta in versions.items():
                data[model_name][version] = asdict(meta)

        with open(self.metadata_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)

    def _calculate_model_hash(self, model_path: str) -> str:
        """Calculate hash of model file for versioning."""
        hash_md5 = hashlib.md5()
        with open(model_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _generate_version(self, model_name: str) -> str:
        """Generate version number for a model."""
        if model_name not in self.metadata:
            return "1.0.0"

        existing_versions = list(self.metadata[model_name].keys())
        if not existing_versions:
            return "1.0.0"

        # Parse semantic versions and increment
        latest_version = max(existing_versions, key=lambda x: [int(i) for i in x.split('.')])
        major, minor, patch = [int(x) for x in latest_version.split('.')]

        # Increment patch version for new registrations
        return f"{major}.{minor}.{patch + 1}"

    def register_model(self, model_path: str, model_name: str,
                      model_type: str = "biomass_predictor",
                      description: str = "",
                      tags: List[str] = None,
                      metrics: Dict[str, float] = None,
                      parameters: Dict[str, Any] = None,
                      dataset_info: Dict[str, Any] = None,
                      training_config: Dict[str, Any] = None) -> str:
        """
        Register a new model version.

        Args:
            model_path: Path to the model file
            model_name: Name of the model
            model_type: Type of model
            description: Description of the model
            tags: List of tags
            metrics: Model performance metrics
            parameters: Model parameters/configuration
            dataset_info: Information about training dataset
            training_config: Training configuration

        Returns:
            Version string of the registered model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Generate version
        version = self._generate_version(model_name)

        # Calculate model hash
        model_hash = self._calculate_model_hash(model_path)

        # Copy model to registry
        model_filename = f"{model_name}_v{version}.pth"
        registry_model_path = os.path.join(self.models_dir, model_filename)

        # Copy file
        import shutil
        shutil.copy2(model_path, registry_model_path)

        # Create metadata
        metadata = ModelMetadata(
            model_name=model_name,
            version=version,
            model_type=model_type,
            description=description,
            tags=tags or [],
            metrics=metrics or {},
            parameters=parameters or {},
            dataset_info=dataset_info or {},
            training_config=training_config or {},
            model_hash=model_hash,
            file_path=registry_model_path
        )

        # Store metadata
        if model_name not in self.metadata:
            self.metadata[model_name] = {}
        self.metadata[model_name][version] = metadata

        # Save to disk
        self._save_metadata()

        print(f"Registered model {model_name} version {version}")
        return version

    def get_model(self, model_name: str, version: str = "latest") -> Optional[ModelMetadata]:
        """Get model metadata."""
        if model_name not in self.metadata:
            return None

        if version == "latest":
            versions = list(self.metadata[model_name].keys())
            if not versions:
                return None
            version = max(versions, key=lambda x: [int(i) for i in x.split('.')])

        return self.metadata[model_name].get(version)

    def list_models(self) -> Dict[str, List[str]]:
        """List all registered models and their versions."""
        return {name: list(versions.keys()) for name, versions in self.metadata.items()}

    def list_active_models(self) -> Dict[str, str]:
        """List active models with their latest versions."""
        active_models = {}
        for model_name, versions in self.metadata.items():
            active_versions = [v for v in versions.values() if v.status == "active"]
            if active_versions:
                latest_active = max(active_versions, key=lambda x: x.version)
                active_models[model_name] = latest_active.version
        return active_models

    def update_model_status(self, model_name: str, version: str, status: str) -> bool:
        """Update model status."""
        model = self.get_model(model_name, version)
        if model:
            model.status = status
            model.updated_at = datetime.now().isoformat()
            self._save_metadata()
            return True
        return False

    def delete_model(self, model_name: str, version: str) -> bool:
        """Delete a model version."""
        if model_name in self.metadata and version in self.metadata[model_name]:
            model = self.metadata[model_name][version]

            # Remove file
            if os.path.exists(model.file_path):
                os.remove(model.file_path)

            # Remove metadata
            del self.metadata[model_name][version]

            # Remove model entry if no versions left
            if not self.metadata[model_name]:
                del self.metadata[model_name]

            self._save_metadata()
            return True
        return False

    def compare_models(self, model_names: List[str], metric: str = "avg_r2") -> pd.DataFrame:
        """Compare models based on a specific metric."""
        import pandas as pd

        comparison_data = []
        for model_name in model_names:
            if model_name in self.metadata:
                for version, metadata in self.metadata[model_name].items():
                    if metric in metadata.metrics:
                        comparison_data.append({
                            'model_name': model_name,
                            'version': version,
                            'metric_value': metadata.metrics[metric],
                            'status': metadata.status,
                            'created_at': metadata.created_at
                        })

        return pd.DataFrame(comparison_data)

    def get_model_history(self, model_name: str) -> List[ModelMetadata]:
        """Get version history for a model."""
        if model_name not in self.metadata:
            return []

        versions = list(self.metadata[model_name].values())
        # Sort by version (semantic versioning)
        versions.sort(key=lambda x: [int(i) for i in x.version.split('.')])
        return versions

    def export_registry(self, export_path: str) -> None:
        """Export registry to a JSON file."""
        export_data = {}
        for model_name, versions in self.metadata.items():
            export_data[model_name] = {}
            for version, metadata in versions.items():
                export_data[model_name][version] = asdict(metadata)

        with open(export_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)

    def import_registry(self, import_path: str) -> None:
        """Import registry from a JSON file."""
        with open(import_path, 'r') as f:
            data = json.load(f)

        for model_name, versions in data.items():
            if model_name not in self.metadata:
                self.metadata[model_name] = {}
            for version, meta_dict in versions.items():
                self.metadata[model_name][version] = ModelMetadata(**meta_dict)

        self._save_metadata()


class ModelVersionControl:
    """Version control system for model artifacts."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def create_release(self, model_name: str, version: str,
                      release_notes: str = "") -> bool:
        """Create a release for a model version."""
        model = self.registry.get_model(model_name, version)
        if not model:
            return False

        # Update status to released
        model.status = "released"
        model.description += f"\n\nRelease Notes: {release_notes}"
        model.updated_at = datetime.now().isoformat()

        self.registry._save_metadata()
        return True

    def rollback_to_version(self, model_name: str, target_version: str) -> bool:
        """Rollback to a previous version."""
        model = self.registry.get_model(model_name, target_version)
        if not model:
            return False

        # Set target version as active
        for version, metadata in self.registry.metadata[model_name].items():
            if version == target_version:
                metadata.status = "active"
            else:
                metadata.status = "archived"

        self.registry._save_metadata()
        return True

    def get_model_lineage(self, model_name: str) -> Dict[str, Any]:
        """Get lineage information for a model."""
        history = self.registry.get_model_history(model_name)

        lineage = {
            'model_name': model_name,
            'total_versions': len(history),
            'active_version': None,
            'latest_version': history[-1].version if history else None,
            'version_timeline': []
        }

        for model in history:
            lineage['version_timeline'].append({
                'version': model.version,
                'created_at': model.created_at,
                'status': model.status,
                'metrics': model.metrics
            })

            if model.status == "active":
                lineage['active_version'] = model.version

        return lineage


def create_model_card(model_metadata: ModelMetadata) -> str:
    """Create a model card in markdown format."""
    card = f"""# Model Card: {model_metadata.model_name}

## Model Details
- **Version**: {model_metadata.version}
- **Type**: {model_metadata.model_type}
- **Framework**: {model_metadata.framework}
- **Created**: {model_metadata.created_at}
- **Status**: {model_metadata.status}

## Description
{model_metadata.description}

## Tags
{', '.join(model_metadata.tags) if model_metadata.tags else 'None'}

## Performance Metrics
"""

    if model_metadata.metrics:
        for metric, value in model_metadata.metrics.items():
            card += f"- **{metric}**: {value:.4f}\n"
    else:
        card += "No metrics available\n"

    card += """
## Training Configuration
"""

    if model_metadata.training_config:
        for key, value in model_metadata.training_config.items():
            card += f"- **{key}**: {value}\n"
    else:
        card += "No training configuration available\n"

    card += """
## Dataset Information
"""

    if model_metadata.dataset_info:
        for key, value in model_metadata.dataset_info.items():
            card += f"- **{key}**: {value}\n"
    else:
        card += "No dataset information available\n"

    return card


if __name__ == "__main__":
    # Example usage
    registry = ModelRegistry()

    # Register a model
    version = registry.register_model(
        model_path="best_model_fold_0.pth",
        model_name="biomass_predictor",
        description="Multi-target biomass prediction model",
        tags=["biomass", "regression", "computer-vision"],
        metrics={"avg_r2": 0.85, "val_loss": 0.15},
        training_config={"epochs": 50, "batch_size": 32}
    )

    print(f"Registered model version: {version}")

    # List models
    models = registry.list_models()
    print("Registered models:", models)

    # Get model metadata
    model_meta = registry.get_model("biomass_predictor", "latest")
    if model_meta:
        print(f"Latest version: {model_meta.version}")
        print(f"Metrics: {model_meta.metrics}")

        # Create model card
        card = create_model_card(model_meta)
        with open("model_card.md", "w") as f:
            f.write(card)

    print("Model registry example completed!")