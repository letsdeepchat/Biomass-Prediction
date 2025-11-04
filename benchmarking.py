"""
Performance benchmarking suite for biomass prediction models.
"""

import os
import time
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class ModelBenchmark:
    """Benchmark individual model performance."""

    def __init__(self, model: torch.nn.Module, model_name: str, device: torch.device):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device

    def benchmark_inference_time(self, dataloader: DataLoader, num_runs: int = 10) -> Dict[str, float]:
        """Benchmark inference time."""
        self.model.eval()

        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start_time = time.time()
                for images, tabular, _ in dataloader:
                    images, tabular = images.to(self.device), tabular.to(self.device)
                    _ = self.model(images, tabular)
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                end_time = time.time()
                times.append(end_time - start_time)

        return {
            'mean_inference_time': np.mean(times),
            'std_inference_time': np.std(times),
            'min_inference_time': np.min(times),
            'max_inference_time': np.max(times),
            'samples_per_second': len(dataloader.dataset) / np.mean(times)
        }

    def benchmark_memory_usage(self, dataloader: DataLoader) -> Dict[str, float]:
        """Benchmark memory usage."""
        if self.device.type != 'cuda':
            return {'memory_usage_mb': 0.0, 'peak_memory_mb': 0.0}

        # Reset memory stats
        torch.cuda.reset_peak_memory_stats()

        self.model.eval()
        with torch.no_grad():
            for images, tabular, _ in dataloader:
                images, tabular = images.to(self.device), tabular.to(self.device)
                _ = self.model(images, tabular)
                break  # Only one batch

        memory_used = torch.cuda.memory_allocated() / (1024**2)  # MB
        peak_memory = torch.cuda.max_memory_allocated() / (1024**2)  # MB

        return {
            'memory_usage_mb': memory_used,
            'peak_memory_mb': peak_memory
        }

    def benchmark_accuracy(self, dataloader: DataLoader) -> Dict[str, float]:
        """Benchmark model accuracy."""
        self.model.eval()

        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for images, tabular, targets in dataloader:
                images, tabular, targets = images.to(self.device), tabular.to(self.device), targets.to(self.device)

                outputs = self.model(images, tabular)
                if isinstance(outputs, tuple):  # Handle uncertainty models
                    outputs = outputs[0]

                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        predictions = np.array(all_predictions)
        targets = np.array(all_targets)

        # Overall metrics
        metrics = {
            'r2': r2_score(targets, predictions),
            'mse': mean_squared_error(targets, predictions),
            'mae': mean_absolute_error(targets, predictions),
            'rmse': np.sqrt(mean_squared_error(targets, predictions))
        }

        # Per-target metrics
        target_names = ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g']
        for i, target_name in enumerate(target_names):
            metrics[f'{target_name}_r2'] = r2_score(targets[:, i], predictions[:, i])
            metrics[f'{target_name}_mse'] = mean_squared_error(targets[:, i], predictions[:, i])

        return metrics

    def run_full_benchmark(self, dataloader: DataLoader) -> Dict[str, Any]:
        """Run complete benchmark suite."""
        print(f"Benchmarking {self.model_name}...")

        results = {
            'model_name': self.model_name,
            'timestamp': pd.Timestamp.now().isoformat()
        }

        # Inference time
        print("  Measuring inference time...")
        inference_results = self.benchmark_inference_time(dataloader)
        results.update({f'inference_{k}': v for k, v in inference_results.items()})

        # Memory usage
        print("  Measuring memory usage...")
        memory_results = self.benchmark_memory_usage(dataloader)
        results.update(memory_results)

        # Accuracy
        print("  Measuring accuracy...")
        accuracy_results = self.benchmark_accuracy(dataloader)
        results.update(accuracy_results)

        # Model size
        param_count = sum(p.numel() for p in self.model.parameters())
        results['parameter_count'] = param_count

        return results


class BenchmarkSuite:
    """Comprehensive benchmarking suite for multiple models."""

    def __init__(self, models: Dict[str, torch.nn.Module], device: torch.device):
        self.models = models
        self.device = device
        self.benchmarks = {}

    def add_model(self, name: str, model: torch.nn.Module):
        """Add model to benchmark suite."""
        self.models[name] = model

    def run_benchmarks(self, dataloader: DataLoader,
                      output_dir: str = "benchmarks") -> pd.DataFrame:
        """Run benchmarks for all models."""
        os.makedirs(output_dir, exist_ok=True)

        results = []
        for name, model in self.models.items():
            benchmark = ModelBenchmark(model, name, self.device)
            result = benchmark.run_full_benchmark(dataloader)
            results.append(result)
            self.benchmarks[name] = result

        # Save results
        results_df = pd.DataFrame(results)
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(output_dir, f"benchmark_results_{timestamp}.csv")
        results_df.to_csv(output_file, index=False)

        return results_df

    def compare_models(self, metric: str = 'r2') -> pd.DataFrame:
        """Compare models based on a specific metric."""
        if not self.benchmarks:
            raise ValueError("No benchmarks available. Run benchmarks first.")

        comparison = []
        for name, results in self.benchmarks.items():
            comparison.append({
                'model': name,
                'metric_value': results.get(metric, 0),
                'inference_time': results.get('inference_mean_inference_time', 0),
                'memory_usage': results.get('memory_usage_mb', 0),
                'parameter_count': results.get('parameter_count', 0)
            })

        return pd.DataFrame(comparison).sort_values('metric_value', ascending=False)

    def plot_comparison(self, output_dir: str = "benchmarks") -> None:
        """Plot benchmark comparison."""
        os.makedirs(output_dir, exist_ok=True)

        if not self.benchmarks:
            return

        try:
            import matplotlib.pyplot as plt

            # Accuracy vs Speed plot
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))

            models = list(self.benchmarks.keys())
            r2_scores = [self.benchmarks[m].get('r2', 0) for m in models]
            inference_times = [self.benchmarks[m].get('inference_mean_inference_time', 0) for m in models]
            memory_usage = [self.benchmarks[m].get('memory_usage_mb', 0) for m in models]
            param_counts = [self.benchmarks[m].get('parameter_count', 0) for m in models]

            # R² vs Inference Time
            axes[0, 0].scatter(inference_times, r2_scores, s=100, alpha=0.7)
            axes[0, 0].set_xlabel('Inference Time (s)')
            axes[0, 0].set_ylabel('R² Score')
            axes[0, 0].set_title('Accuracy vs Speed')
            axes[0, 0].grid(True, alpha=0.3)

            # Add model labels
            for i, model in enumerate(models):
                axes[0, 0].annotate(model, (inference_times[i], r2_scores[i]),
                                   xytext=(5, 5), textcoords='offset points')

            # Memory Usage
            axes[0, 1].bar(models, memory_usage)
            axes[0, 1].set_ylabel('Memory Usage (MB)')
            axes[0, 1].set_title('Memory Usage Comparison')
            axes[0, 1].tick_params(axis='x', rotation=45)

            # Parameter Count
            axes[1, 0].bar(models, param_counts)
            axes[1, 0].set_ylabel('Parameter Count')
            axes[1, 0].set_title('Model Size Comparison')
            axes[1, 0].tick_params(axis='x', rotation=45)

            # R² Scores
            axes[1, 1].bar(models, r2_scores)
            axes[1, 1].set_ylabel('R² Score')
            axes[1, 1].set_title('Accuracy Comparison')
            axes[1, 1].tick_params(axis='x', rotation=45)

            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "benchmark_comparison.png"),
                       dpi=300, bbox_inches='tight')
            plt.close()

        except ImportError:
            print("Matplotlib not available for plotting")


class ScalabilityBenchmark:
    """Benchmark model scalability with different batch sizes and input sizes."""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device

    def benchmark_batch_sizes(self, base_batch_size: int = 32,
                            max_batch_size: int = 256) -> Dict[str, List[float]]:
        """Benchmark performance with different batch sizes."""
        batch_sizes = []
        inference_times = []
        memory_usage = []

        current_batch = base_batch_size
        while current_batch <= max_batch_size:
            try:
                # Create dummy batch
                images = torch.randn(current_batch, 3, 224, 224).to(self.device)
                tabular = torch.randn(current_batch, 4).to(self.device)

                # Warm up
                with torch.no_grad():
                    for _ in range(3):
                        _ = self.model(images, tabular)

                # Benchmark
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                start_time = time.time()

                with torch.no_grad():
                    for _ in range(10):  # 10 runs
                        _ = self.model(images, tabular)

                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                end_time = time.time()

                avg_time = (end_time - start_time) / 10
                samples_per_sec = current_batch / avg_time

                batch_sizes.append(current_batch)
                inference_times.append(samples_per_sec)

                if self.device.type == 'cuda':
                    mem_usage = torch.cuda.max_memory_allocated() / (1024**2)  # MB
                    memory_usage.append(mem_usage)

                print(f"Batch size {current_batch}: {samples_per_sec:.1f} samples/sec")

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"Batch size {current_batch}: Out of memory")
                    break
                else:
                    raise e

            current_batch *= 2

        return {
            'batch_sizes': batch_sizes,
            'throughput': inference_times,
            'memory_usage': memory_usage
        }

    def benchmark_input_sizes(self, base_size: int = 224,
                            sizes: List[int] = None) -> Dict[str, List[float]]:
        """Benchmark performance with different input image sizes."""
        if sizes is None:
            sizes = [128, 160, 192, 224, 256, 288]

        input_sizes = []
        inference_times = []

        batch_size = 8  # Small batch for memory efficiency

        for size in sizes:
            try:
                # Create dummy batch
                images = torch.randn(batch_size, 3, size, size).to(self.device)
                tabular = torch.randn(batch_size, 4).to(self.device)

                # Benchmark
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                start_time = time.time()

                with torch.no_grad():
                    for _ in range(5):  # 5 runs
                        _ = self.model(images, tabular)

                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                end_time = time.time()

                avg_time = (end_time - start_time) / 5

                input_sizes.append(size)
                inference_times.append(avg_time)

                print(f"Input size {size}x{size}: {avg_time:.4f} seconds")

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"Input size {size}x{size}: Out of memory")
                    break
                else:
                    raise e

        return {
            'input_sizes': input_sizes,
            'inference_times': inference_times
        }


def create_model_benchmark_suite(models: Dict[str, torch.nn.Module],
                               device: torch.device) -> BenchmarkSuite:
    """Create a comprehensive benchmark suite."""
    return BenchmarkSuite(models, device)


def run_automated_benchmarking(train_df: pd.DataFrame, device: torch.device,
                              output_dir: str = "automated_benchmarks") -> Dict[str, Any]:
    """Run automated benchmarking pipeline."""
    from dataset import BiomassDataset
    from utils import get_image_transforms

    os.makedirs(output_dir, exist_ok=True)

    # Prepare data
    train_df_pivot = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Create dataset
    val_transform = get_image_transforms(train=False)
    val_dataset = BiomassDataset(
        train_df_pivot, 'train/', ['Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        ['Dry_Clover_g', 'Dry_Dead_g', 'Dry_Green_g', 'Dry_Total_g', 'GDM_g'],
        val_transform, is_train=True
    )

    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Import models
    from model import BiomassModel, BiomassModelV2
    from advanced_model import AdvancedBiomassModel

    models = {
        'BiomassModel': BiomassModel(num_tabular_features=4, num_targets=5),
        'BiomassModelV2': BiomassModelV2(num_tabular_features=4, num_targets=5),
        'AdvancedBiomassModel': AdvancedBiomassModel(num_tabular_features=4, num_targets=5)
    }

    # Create and run benchmark suite
    suite = create_model_benchmark_suite(models, device)
    results_df = suite.run_benchmarks(val_loader, output_dir)

    # Generate comparison plots
    suite.plot_comparison(output_dir)

    # Run scalability benchmarks
    print("\nRunning scalability benchmarks...")
    scalability_results = {}

    for model_name, model in models.items():
        print(f"\nBenchmarking {model_name} scalability...")
        scaler = ScalabilityBenchmark(model, device)

        # Batch size scaling
        batch_results = scaler.benchmark_batch_sizes()
        scalability_results[f"{model_name}_batch_scaling"] = batch_results

        # Input size scaling
        size_results = scaler.benchmark_input_sizes()
        scalability_results[f"{model_name}_size_scaling"] = size_results

    # Save scalability results
    import json
    with open(os.path.join(output_dir, "scalability_results.json"), 'w') as f:
        json.dump(scalability_results, f, indent=2, default=str)

    return {
        'benchmark_results': results_df,
        'scalability_results': scalability_results,
        'output_dir': output_dir
    }


if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Setting up automated benchmarking...")

    # Load sample data
    try:
        train_df = pd.read_csv('train.csv')
        results = run_automated_benchmarking(train_df, device)
        print(f"Benchmarking completed! Results saved to: {results['output_dir']}")

        # Print summary
        benchmark_df = results['benchmark_results']
        print("\nBenchmark Summary:")
        print(benchmark_df[['model_name', 'r2', 'inference_mean_inference_time',
                           'memory_usage_mb']].to_string(index=False))

    except FileNotFoundError:
        print("Train data not found. Please ensure train.csv exists.")
    except Exception as e:
        print(f"Benchmarking failed: {e}")