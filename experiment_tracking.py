"""
Experiment tracking module using MLflow for biomass prediction.
"""

import os
import mlflow
import mlflow.pytorch
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
import json


class ExperimentTracker:
    """MLflow-based experiment tracking for biomass prediction."""

    def __init__(self, experiment_name: str = "biomass_prediction"):
        """Initialize experiment tracker."""
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name
        self.run_id = None

    def start_run(self, run_name: Optional[str] = None) -> str:
        """Start a new MLflow run."""
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        mlflow.start_run(run_name=run_name)
        self.run_id = mlflow.active_run().info.run_id
        return self.run_id

    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to MLflow."""
        for key, value in params.items():
            mlflow.log_param(key, value)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics to MLflow."""
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)

    def log_model(self, model: Any, model_name: str = "model") -> None:
        """Log PyTorch model to MLflow."""
        mlflow.pytorch.log_model(model, model_name)

    def log_artifacts(self, local_path: str, artifact_path: str = "artifacts") -> None:
        """Log artifacts to MLflow."""
        mlflow.log_artifacts(local_path, artifact_path)

    def log_config(self, config_dict: Dict[str, Any]) -> None:
        """Log configuration as JSON artifact."""
        config_path = "config.json"
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)
        mlflow.log_artifact(config_path, "config")
        os.remove(config_path)  # Clean up

    def log_data_stats(self, train_df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None) -> None:
        """Log dataset statistics."""
        stats = {
            "train_samples": len(train_df),
            "train_features": len(train_df.columns),
            "target_columns": [col for col in train_df.columns if col in ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']],
        }

        if val_df is not None:
            stats.update({
                "val_samples": len(val_df),
                "val_features": len(val_df.columns)
            })

        # Log target statistics
        for col in stats["target_columns"]:
            if col in train_df.columns:
                stats[f"train_{col}_mean"] = train_df[col].mean()
                stats[f"train_{col}_std"] = train_df[col].std()
                stats[f"train_{col}_min"] = train_df[col].min()
                stats[f"train_{col}_max"] = train_df[col].max()

        self.log_metrics(stats)

    def log_training_metrics(self, epoch: int, train_loss: float, val_loss: float,
                           val_r2: float, learning_rate: float) -> None:
        """Log training metrics for a specific epoch."""
        metrics = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_r2": val_r2,
            "learning_rate": learning_rate
        }
        self.log_metrics(metrics, step=epoch)

    def log_fold_results(self, fold: int, fold_score: float, fold_scores: list) -> None:
        """Log cross-validation fold results."""
        metrics = {
            f"fold_{fold}_r2": fold_score,
            "avg_r2_so_far": np.mean(fold_scores),
            "std_r2_so_far": np.std(fold_scores)
        }
        self.log_metrics(metrics)

    def log_final_results(self, final_metrics: Dict[str, float]) -> None:
        """Log final model evaluation metrics."""
        self.log_metrics(final_metrics)

    def end_run(self) -> None:
        """End the current MLflow run."""
        mlflow.end_run()

    def get_run_info(self) -> Dict[str, Any]:
        """Get information about the current run."""
        if mlflow.active_run() is None:
            return {}

        run = mlflow.active_run()
        return {
            "run_id": run.info.run_id,
            "experiment_id": run.info.experiment_id,
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time
        }


def setup_experiment_tracking(experiment_name: str = "biomass_prediction") -> ExperimentTracker:
    """Setup experiment tracking with MLflow."""
    return ExperimentTracker(experiment_name)


def compare_experiments(experiment_name: str = "biomass_prediction") -> pd.DataFrame:
    """Compare experiments and return results as DataFrame."""
    client = mlflow.tracking.MlflowClient()

    # Get experiment
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")

    # Get all runs
    runs = client.search_runs([experiment.experiment_id])

    # Extract relevant information
    results = []
    for run in runs:
        result = {
            "run_id": run.info.run_id,
            "run_name": run.info.run_name or "",
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
        }

        # Add parameters
        for key, value in run.data.params.items():
            result[f"param_{key}"] = value

        # Add metrics
        for key, value in run.data.metrics.items():
            result[f"metric_{key}"] = value

        results.append(result)

    return pd.DataFrame(results)


# Context manager for experiment tracking
class ExperimentContext:
    """Context manager for MLflow experiment tracking."""

    def __init__(self, tracker: ExperimentTracker, run_name: Optional[str] = None):
        self.tracker = tracker
        self.run_name = run_name

    def __enter__(self):
        self.tracker.start_run(self.run_name)
        return self.tracker

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.tracker.end_run()


if __name__ == "__main__":
    # Example usage
    tracker = setup_experiment_tracking()

    with ExperimentContext(tracker, "example_run") as exp:
        # Log parameters
        exp.log_params({
            "learning_rate": 1e-4,
            "batch_size": 32,
            "model": "BiomassModel"
        })

        # Log metrics
        exp.log_metrics({
            "train_loss": 0.5,
            "val_r2": 0.75
        })

        print(f"Experiment run ID: {exp.run_id}")

    # Compare experiments
    results_df = compare_experiments()
    print("Experiment comparison:")
    print(results_df.head())