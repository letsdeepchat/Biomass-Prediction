"""
Comprehensive logging and monitoring system for biomass prediction.
"""

import os
import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional, List
from functools import wraps
import psutil
import GPUtil
import warnings
warnings.filterwarnings('ignore')


class PerformanceMonitor:
    """Monitor system and model performance metrics."""

    def __init__(self):
        self.start_time = None
        self.gpu_available = len(GPUtil.getGPUs()) > 0

    def start_monitoring(self):
        """Start performance monitoring."""
        self.start_time = time.time()

    def get_system_metrics(self) -> Dict[str, Any]:
        """Get current system performance metrics."""
        metrics = {
            'timestamp': datetime.now().isoformat(),
            'cpu_percent': psutil.cpu_percent(interval=1),
            'memory_percent': psutil.virtual_memory().percent,
            'memory_used_gb': psutil.virtual_memory().used / (1024**3),
            'memory_available_gb': psutil.virtual_memory().available / (1024**3),
        }

        if self.gpu_available:
            try:
                gpus = GPUtil.getGPUs()
                gpu_metrics = {}
                for i, gpu in enumerate(gpus):
                    gpu_metrics[f'gpu_{i}_utilization'] = gpu.load * 100
                    gpu_metrics[f'gpu_{i}_memory_used'] = gpu.memoryUsed
                    gpu_metrics[f'gpu_{i}_memory_total'] = gpu.memoryTotal
                    gpu_metrics[f'gpu_{i}_temperature'] = gpu.temperature
                metrics.update(gpu_metrics)
            except:
                pass

        return metrics

    def get_elapsed_time(self) -> float:
        """Get elapsed time since monitoring started."""
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time


class ExperimentLogger:
    """Comprehensive logging for ML experiments."""

    def __init__(self, log_dir: str = "logs", experiment_name: str = "biomass_prediction"):
        """
        Initialize experiment logger.

        Args:
            log_dir: Directory to store logs
            experiment_name: Name of the experiment
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create log directory
        self.run_log_dir = os.path.join(log_dir, f"{experiment_name}_{self.run_id}")
        os.makedirs(self.run_log_dir, exist_ok=True)

        # Setup logging
        self._setup_logging()

        # Performance monitor
        self.monitor = PerformanceMonitor()

        # Metrics storage
        self.metrics_history = []
        self.system_metrics_history = []

    def _setup_logging(self):
        """Setup logging configuration."""
        log_file = os.path.join(self.run_log_dir, "experiment.log")

        # Create logger
        self.logger = logging.getLogger(f"{self.experiment_name}_{self.run_id}")
        self.logger.setLevel(logging.INFO)

        # Remove existing handlers
        self.logger.handlers = []

        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)

    def log_experiment_start(self, config: Dict[str, Any]):
        """Log experiment start with configuration."""
        self.monitor.start_monitoring()

        self.logger.info("="*50)
        self.logger.info(f"STARTING EXPERIMENT: {self.experiment_name}")
        self.logger.info(f"Run ID: {self.run_id}")
        self.logger.info("="*50)

        self.logger.info("Configuration:")
        for key, value in config.items():
            self.logger.info(f"  {key}: {value}")

        self.logger.info("System Information:")
        system_info = self.get_system_info()
        for key, value in system_info.items():
            self.logger.info(f"  {key}: {value}")

    def log_epoch(self, epoch: int, train_metrics: Dict[str, float],
                  val_metrics: Dict[str, float], lr: float):
        """Log training epoch metrics."""
        self.logger.info(f"Epoch {epoch}:")
        self.logger.info(f"  Train - Loss: {train_metrics.get('loss', 'N/A'):.4f}, "
                        f"R²: {train_metrics.get('r2', 'N/A'):.4f}")
        self.logger.info(f"  Val - Loss: {val_metrics.get('loss', 'N/A'):.4f}, "
                        f"R²: {val_metrics.get('r2', 'N/A'):.4f}")
        self.logger.info(f"  Learning Rate: {lr:.6f}")

        # Store metrics
        epoch_data = {
            'epoch': epoch,
            'train_loss': train_metrics.get('loss'),
            'train_r2': train_metrics.get('r2'),
            'val_loss': val_metrics.get('loss'),
            'val_r2': val_metrics.get('r2'),
            'learning_rate': lr,
            'timestamp': datetime.now().isoformat()
        }
        self.metrics_history.append(epoch_data)

    def log_fold_result(self, fold: int, score: float, best_score: float):
        """Log cross-validation fold result."""
        self.logger.info(f"Fold {fold} completed - R²: {score:.4f} "
                        f"(Best: {best_score:.4f})")

    def log_system_metrics(self):
        """Log current system metrics."""
        metrics = self.monitor.get_system_metrics()
        self.system_metrics_history.append(metrics)

        self.logger.info("System Metrics:")
        for key, value in metrics.items():
            if key != 'timestamp':
                self.logger.info(f"  {key}: {value}")

    def log_model_checkpoint(self, epoch: int, val_r2: float, filepath: str):
        """Log model checkpoint saving."""
        self.logger.info(f"Saved checkpoint at epoch {epoch} "
                        f"(Val R²: {val_r2:.4f}) to {filepath}")

    def log_experiment_end(self, final_metrics: Dict[str, float]):
        """Log experiment completion."""
        elapsed_time = self.monitor.get_elapsed_time()

        self.logger.info("="*50)
        self.logger.info("EXPERIMENT COMPLETED")
        self.logger.info("="*50)
        self.logger.info(f"Total time: {elapsed_time:.2f} seconds")

        self.logger.info("Final Metrics:")
        for key, value in final_metrics.items():
            self.logger.info(f"  {key}: {value:.4f}")

        # Save metrics to file
        self._save_metrics_to_file()

    def log_error(self, error: Exception, context: str = ""):
        """Log error with context."""
        self.logger.error(f"Error in {context}: {str(error)}")
        self.logger.error(f"Error type: {type(error).__name__}")

    def log_warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)

    def log_info(self, message: str):
        """Log info message."""
        self.logger.info(message)

    def _save_metrics_to_file(self):
        """Save metrics history to file."""
        import json

        # Save training metrics
        metrics_file = os.path.join(self.run_log_dir, "metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)

        # Save system metrics
        system_file = os.path.join(self.run_log_dir, "system_metrics.json")
        with open(system_file, 'w') as f:
            json.dump(self.system_metrics_history, f, indent=2)

    def get_system_info(self) -> Dict[str, Any]:
        """Get system information."""
        info = {
            'cpu_count': psutil.cpu_count(),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'memory_total_gb': psutil.virtual_memory().total / (1024**3),
        }

        if self.gpu_available:
            try:
                gpus = GPUtil.getGPUs()
                gpu_info = []
                for gpu in gpus:
                    gpu_info.append({
                        'name': gpu.name,
                        'memory_total': gpu.memoryTotal,
                        'driver': gpu.driver
                    })
                info['gpus'] = gpu_info
            except:
                info['gpus'] = "GPU info unavailable"

        return info


def log_function_call(func):
    """Decorator to log function calls."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(__name__)
        logger.info(f"Calling {func.__name__}")

        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            logger.info(f"{func.__name__} completed in {elapsed_time:.2f}s")
            return result
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {elapsed_time:.2f}s: {e}")
            raise

    return wrapper


class MetricsTracker:
    """Track and compute various ML metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.predictions = []
        self.targets = []
        self.losses = []

    def update(self, preds: Any, targets: Any, loss: Optional[float] = None):
        """Update metrics with new batch."""
        import torch

        if isinstance(preds, torch.Tensor):
            preds = preds.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.detach().cpu().numpy()

        self.predictions.extend(preds.flatten())
        self.targets.extend(targets.flatten())

        if loss is not None:
            self.losses.append(loss)

    def compute_metrics(self) -> Dict[str, float]:
        """Compute comprehensive metrics."""
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        import numpy as np

        if not self.predictions or not self.targets:
            return {}

        predictions = np.array(self.predictions)
        targets = np.array(self.targets)

        metrics = {
            'r2': r2_score(targets, predictions),
            'mse': mean_squared_error(targets, predictions),
            'mae': mean_absolute_error(targets, predictions),
            'rmse': np.sqrt(mean_squared_error(targets, predictions)),
        }

        # Add weighted R² for competition metric
        from utils import calculate_weighted_r2, get_target_weights

        # For multi-target, compute average
        if len(targets.shape) > 1 and targets.shape[1] > 1:
            r2_scores = []
            for i in range(targets.shape[1]):
                weights = np.full(len(targets), get_target_weights(['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'][i]))
                r2_scores.append(calculate_weighted_r2(targets[:, i], predictions[:, i], weights))
            metrics['weighted_r2_avg'] = np.mean(r2_scores)
        else:
            weights = np.full(len(targets), 1.0)
            metrics['weighted_r2'] = calculate_weighted_r2(targets, predictions, weights)

        if self.losses:
            metrics['avg_loss'] = np.mean(self.losses)

        return metrics


class AlertSystem:
    """Alert system for monitoring model performance."""

    def __init__(self, logger: ExperimentLogger):
        self.logger = logger
        self.thresholds = {
            'min_r2': 0.5,
            'max_loss': 1.0,
            'max_memory_percent': 90.0
        }

    def check_performance_alerts(self, metrics: Dict[str, float]) -> List[str]:
        """Check for performance alerts."""
        alerts = []

        if 'r2' in metrics and metrics['r2'] < self.thresholds['min_r2']:
            alerts.append(f"Low R² score: {metrics['r2']:.4f} < {self.thresholds['min_r2']}")

        if 'loss' in metrics and metrics['loss'] > self.thresholds['max_loss']:
            alerts.append(f"High loss: {metrics['loss']:.4f} > {self.thresholds['max_loss']}")

        return alerts

    def check_system_alerts(self, system_metrics: Dict[str, Any]) -> List[str]:
        """Check for system alerts."""
        alerts = []

        memory_percent = system_metrics.get('memory_percent', 0)
        if memory_percent > self.thresholds['max_memory_percent']:
            alerts.append(f"High memory usage: {memory_percent:.1f}% > {self.thresholds['max_memory_percent']}%")

        return alerts

    def send_alerts(self, alerts: List[str]):
        """Send alerts through logging system."""
        for alert in alerts:
            self.logger.log_warning(f"ALERT: {alert}")


def create_comprehensive_logger(experiment_name: str = "biomass_prediction") -> ExperimentLogger:
    """Create a comprehensive experiment logger."""
    return ExperimentLogger(experiment_name=experiment_name)


if __name__ == "__main__":
    # Example usage
    logger = create_comprehensive_logger("test_experiment")

    # Log experiment start
    config = {
        "model": "BiomassModel",
        "batch_size": 32,
        "learning_rate": 1e-4,
        "epochs": 50
    }
    logger.log_experiment_start(config)

    # Log some epochs
    for epoch in range(3):
        train_metrics = {"loss": 0.5 - epoch * 0.1, "r2": 0.7 + epoch * 0.05}
        val_metrics = {"loss": 0.6 - epoch * 0.1, "r2": 0.65 + epoch * 0.05}
        logger.log_epoch(epoch + 1, train_metrics, val_metrics, 1e-4)

        # Log system metrics occasionally
        if epoch % 2 == 0:
            logger.log_system_metrics()

    # Log experiment end
    final_metrics = {"avg_r2": 0.75, "final_loss": 0.4}
    logger.log_experiment_end(final_metrics)

    print("Logging example completed!")
    print(f"Logs saved to: {logger.run_log_dir}")