"""
Reproducibility features for biomass prediction experiments.
"""

import os
import json
import hashlib
import random
from datetime import datetime
from typing import Dict, Any, Optional, List
import torch
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class ReproducibilityManager:
    """Manager for ensuring experiment reproducibility."""

    def __init__(self, experiment_name: str = "biomass_prediction"):
        """
        Initialize reproducibility manager.

        Args:
            experiment_name: Name of the experiment
        """
        self.experiment_name = experiment_name
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.seeds = {}
        self.config_hash = None
        self.environment_hash = None

    def set_global_seed(self, seed: int = 42) -> None:
        """Set global seed for all random number generators."""
        self.seeds['global'] = seed

        # Python random
        random.seed(seed)

        # NumPy
        np.random.seed(seed)

        # PyTorch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # PyTorch deterministic operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Python hash seed (for dict/set ordering)
        os.environ['PYTHONHASHSEED'] = str(seed)

    def set_experiment_seed(self, seed: Optional[int] = None) -> int:
        """Set experiment-specific seed."""
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        self.seeds['experiment'] = seed
        return seed

    def get_deterministic_dataloader_workers(self) -> int:
        """Get deterministic number of DataLoader workers."""
        return min(4, os.cpu_count() or 2)  # Limit to prevent randomness

    def hash_config(self, config: Dict[str, Any]) -> str:
        """Create hash of configuration for tracking."""
        # Sort keys for consistent hashing
        config_str = json.dumps(config, sort_keys=True, default=str)
        self.config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:16]
        return self.config_hash

    def hash_environment(self) -> str:
        """Create hash of environment for tracking."""
        env_info = {
            'python_version': os.sys.version,
            'torch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
            'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
            'cpu_count': os.cpu_count(),
            'platform': os.sys.platform,
        }

        env_str = json.dumps(env_info, sort_keys=True, default=str)
        self.environment_hash = hashlib.sha256(env_str.encode()).hexdigest()[:16]
        return self.environment_hash

    def save_reproducibility_info(self, output_dir: str = "reproducibility") -> str:
        """Save reproducibility information."""
        os.makedirs(output_dir, exist_ok=True)

        info = {
            'experiment_name': self.experiment_name,
            'run_id': self.run_id,
            'seeds': self.seeds,
            'config_hash': self.config_hash,
            'environment_hash': self.environment_hash,
            'timestamp': datetime.now().isoformat(),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED'),
        }

        filepath = os.path.join(output_dir, f"{self.experiment_name}_{self.run_id}_reproducibility.json")
        with open(filepath, 'w') as f:
            json.dump(info, f, indent=2, default=str)

        return filepath

    def load_reproducibility_info(self, filepath: str) -> Dict[str, Any]:
        """Load reproducibility information."""
        with open(filepath, 'r') as f:
            return json.load(f)

    def verify_reproducibility(self, saved_info: Dict[str, Any]) -> bool:
        """Verify current setup matches saved reproducibility info."""
        current_env_hash = self.hash_environment()

        checks = {
            'environment_match': current_env_hash == saved_info.get('environment_hash'),
            'python_hash_seed': os.environ.get('PYTHONHASHSEED') == saved_info.get('python_hash_seed'),
        }

        return all(checks.values())


class RequirementsManager:
    """Manager for handling requirements and dependencies."""

    def __init__(self, requirements_file: str = "requirements.txt"):
        self.requirements_file = requirements_file
        self.pinned_requirements = {}

    def pin_requirements(self, packages: List[str] = None) -> Dict[str, str]:
        """Pin current package versions."""
        if packages is None:
            packages = [
                'torch', 'torchvision', 'numpy', 'pandas', 'scikit-learn',
                'matplotlib', 'seaborn', 'tqdm', 'timm', 'albumentations',
                'optuna', 'mlflow', 'shap', 'pytest'
            ]

        pinned = {}
        for package in packages:
            try:
                version = self._get_package_version(package)
                pinned[package] = version
            except:
                pinned[package] = "unknown"

        self.pinned_requirements = pinned
        return pinned

    def _get_package_version(self, package_name: str) -> str:
        """Get version of installed package."""
        try:
            import importlib
            module = importlib.import_module(package_name.replace('-', '_'))
            return getattr(module, '__version__', 'unknown')
        except:
            return 'not_installed'

    def save_pinned_requirements(self, output_file: str = "requirements_pinned.txt") -> None:
        """Save pinned requirements to file."""
        with open(output_file, 'w') as f:
            f.write("# Pinned requirements for reproducibility\n")
            f.write(f"# Generated on: {datetime.now().isoformat()}\n\n")

            for package, version in self.pinned_requirements.items():
                if version != 'unknown' and version != 'not_installed':
                    f.write(f"{package}=={version}\n")
                else:
                    f.write(f"# {package}: {version}\n")

    def verify_requirements(self, requirements_file: str = "requirements_pinned.txt") -> bool:
        """Verify that current packages match pinned requirements."""
        if not os.path.exists(requirements_file):
            return False

        with open(requirements_file, 'r') as f:
            lines = [line.strip() for line in f if line.strip() and not line.startswith('#')]

        mismatches = []
        for line in lines:
            if '==' in line:
                package, required_version = line.split('==', 1)
                current_version = self._get_package_version(package)

                if current_version != required_version:
                    mismatches.append(f"{package}: required {required_version}, current {current_version}")

        if mismatches:
            print("Requirements mismatches:")
            for mismatch in mismatches:
                print(f"  - {mismatch}")
            return False

        return True


class DataVersioning:
    """Version control for datasets."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.versions = {}

    def create_data_snapshot(self, data_files: List[str], version_name: str = None) -> str:
        """Create a snapshot of current data state."""
        if version_name is None:
            version_name = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        snapshot_dir = os.path.join(self.data_dir, "snapshots", version_name)
        os.makedirs(snapshot_dir, exist_ok=True)

        # Copy data files
        import shutil
        for file_path in data_files:
            if os.path.exists(file_path):
                filename = os.path.basename(file_path)
                shutil.copy2(file_path, os.path.join(snapshot_dir, filename))

        # Create metadata
        metadata = {
            'version': version_name,
            'created_at': datetime.now().isoformat(),
            'files': [os.path.basename(f) for f in data_files],
            'file_hashes': {}
        }

        # Calculate file hashes
        for file_path in data_files:
            if os.path.exists(file_path):
                filename = os.path.basename(file_path)
                file_hash = self._calculate_file_hash(file_path)
                metadata['file_hashes'][filename] = file_hash

        # Save metadata
        metadata_file = os.path.join(snapshot_dir, "metadata.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        self.versions[version_name] = metadata
        return version_name

    def _calculate_file_hash(self, filepath: str) -> str:
        """Calculate SHA256 hash of file."""
        hash_sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def verify_data_integrity(self, version_name: str) -> bool:
        """Verify data integrity for a version."""
        if version_name not in self.versions:
            return False

        metadata = self.versions[version_name]
        snapshot_dir = os.path.join(self.data_dir, "snapshots", version_name)

        for filename, expected_hash in metadata['file_hashes'].items():
            filepath = os.path.join(snapshot_dir, filename)
            if not os.path.exists(filepath):
                print(f"File missing: {filename}")
                return False

            current_hash = self._calculate_file_hash(filepath)
            if current_hash != expected_hash:
                print(f"Hash mismatch for {filename}")
                return False

        return True

    def list_data_versions(self) -> Dict[str, Any]:
        """List available data versions."""
        return self.versions.copy()


class ExperimentReplicator:
    """Replicate experiments with exact same conditions."""

    def __init__(self, reproducibility_manager: ReproducibilityManager):
        self.repro_manager = reproducibility_manager
        self.original_config = None

    def save_experiment_state(self, config: Dict[str, Any],
                            model_state: Dict[str, Any],
                            output_dir: str = "experiment_states") -> str:
        """Save complete experiment state for replication."""
        os.makedirs(output_dir, exist_ok=True)

        state = {
            'config': config,
            'model_state_keys': list(model_state.keys()),
            'reproducibility_info': {
                'seeds': self.repro_manager.seeds,
                'config_hash': self.repro_manager.config_hash,
                'environment_hash': self.repro_manager.environment_hash,
            },
            'timestamp': datetime.now().isoformat(),
        }

        state_file = os.path.join(output_dir, f"experiment_state_{self.repro_manager.run_id}.json")
        with open(state_file, 'w') as f:
            json.dump(state, f, indent=2, default=str)

        # Save model state separately
        model_file = os.path.join(output_dir, f"model_state_{self.repro_manager.run_id}.pth")
        torch.save(model_state, model_file)

        self.original_config = config
        return state_file

    def replicate_experiment(self, state_file: str, model_class: Any) -> tuple:
        """Replicate experiment from saved state."""
        # Load state
        with open(state_file, 'r') as f:
            state = json.load(f)

        # Set seeds
        seeds = state['reproducibility_info']['seeds']
        if 'global' in seeds:
            self.repro_manager.set_global_seed(seeds['global'])

        # Load model
        model_file = state_file.replace('_state_', '_model_').replace('.json', '.pth')
        model_state = torch.load(model_file, map_location='cpu')

        # Create model with saved config
        config = state['config']
        model = model_class(**config)
        model.load_state_dict(model_state)

        return model, config


def setup_reproducible_experiment(experiment_name: str = "biomass_prediction",
                                global_seed: int = 42) -> ReproducibilityManager:
    """Setup a reproducible experiment environment."""
    # Create reproducibility manager
    repro_manager = ReproducibilityManager(experiment_name)

    # Set global seed
    repro_manager.set_global_seed(global_seed)

    # Hash environment
    repro_manager.hash_environment()

    return repro_manager


def create_experiment_dockerfile(requirements_file: str = "requirements_pinned.txt") -> str:
    """Create Dockerfile for reproducible experiments."""
    dockerfile_content = f"""FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    git \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY {requirements_file} .
RUN pip install --no-cache-dir -r {requirements_file}

# Copy source code
COPY . .

# Set environment variables for reproducibility
ENV PYTHONHASHSEED=42
ENV CUDNN_DETERMINISTIC=1
ENV CUDNN_BENCHMARK=0

# Default command
CMD ["python", "main.py"]
"""

    with open("Dockerfile.reproducible", "w") as f:
        f.write(dockerfile_content)

    return "Dockerfile.reproducible"


if __name__ == "__main__":
    # Example usage
    print("Setting up reproducible experiment...")

    # Setup reproducibility
    repro_manager = setup_reproducible_experiment("biomass_test", global_seed=42)

    # Hash a sample config
    sample_config = {
        "batch_size": 32,
        "learning_rate": 1e-4,
        "model": "BiomassModel"
    }
    config_hash = repro_manager.hash_config(sample_config)
    print(f"Config hash: {config_hash}")

    # Save reproducibility info
    info_file = repro_manager.save_reproducibility_info()
    print(f"Reproducibility info saved to: {info_file}")

    # Pin requirements
    req_manager = RequirementsManager()
    pinned = req_manager.pin_requirements()
    req_manager.save_pinned_requirements()
    print("Requirements pinned and saved")

    # Create Dockerfile
    dockerfile = create_experiment_dockerfile()
    print(f"Dockerfile created: {dockerfile}")

    print("Reproducibility setup completed!")