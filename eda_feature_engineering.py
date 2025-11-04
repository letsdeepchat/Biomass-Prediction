"""
Comprehensive Exploratory Data Analysis (EDA) and feature engineering for biomass prediction.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *
from typing import Dict, List, Tuple, Any


class BiomassEDA:
    """Comprehensive EDA for biomass prediction dataset."""

    def __init__(self, train_df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None):
        self.train_df = train_df.copy()
        self.test_df = test_df.copy() if test_df is not None else None
        self.target_cols = TARGET_COLS
        self.feature_cols = TABULAR_FEATURES + CATEGORICAL_FEATURES

    def basic_statistics(self) -> Dict[str, Any]:
        """Generate basic statistics for the dataset."""
        stats = {
            'train_shape': self.train_df.shape,
            'test_shape': self.test_df.shape if self.test_df is not None else None,
            'missing_values': self.train_df.isnull().sum().to_dict(),
            'data_types': self.train_df.dtypes.to_dict()
        }

        # Target statistics
        target_stats = {}
        for col in self.target_cols:
            if col in self.train_df.columns:
                target_stats[col] = {
                    'mean': self.train_df[col].mean(),
                    'std': self.train_df[col].std(),
                    'min': self.train_df[col].min(),
                    'max': self.train_df[col].max(),
                    'skewness': self.train_df[col].skew(),
                    'kurtosis': self.train_df[col].kurtosis()
                }
        stats['target_stats'] = target_stats

        return stats

    def plot_target_distributions(self, save_path: str = "eda_plots") -> None:
        """Plot target variable distributions."""
        os.makedirs(save_path, exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()

        for i, col in enumerate(self.target_cols):
            if col in self.train_df.columns and i < len(axes):
                sns.histplot(self.train_df[col], ax=axes[i], kde=True)
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')

        plt.tight_layout()
        plt.savefig(f"{save_path}/target_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()

    def plot_correlation_matrix(self, save_path: str = "eda_plots") -> None:
        """Plot correlation matrix for all features and targets."""
        os.makedirs(save_path, exist_ok=True)

        # Select numeric columns
        numeric_cols = self.train_df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.train_df[numeric_cols].corr()

        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig(f"{save_path}/correlation_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()

    def plot_feature_target_relationships(self, save_path: str = "eda_plots") -> None:
        """Plot relationships between features and targets."""
        os.makedirs(save_path, exist_ok=True)

        features = TABULAR_FEATURES + CATEGORICAL_FEATURES

        for feature in features:
            if feature not in self.train_df.columns:
                continue

            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.ravel()

            for i, target in enumerate(self.target_cols):
                if target in self.train_df.columns and i < len(axes):
                    ax = axes[i]

                    if feature in CATEGORICAL_FEATURES:
                        sns.boxplot(data=self.train_df, x=feature, y=target, ax=ax)
                    else:
                        sns.scatterplot(data=self.train_df, x=feature, y=target, ax=ax)
                        # Add trend line
                        try:
                            sns.regplot(data=self.train_df, x=feature, y=target, ax=ax,
                                      scatter=False, color='red', line_kws={'linewidth': 2})
                        except:
                            pass

                    ax.set_title(f'{feature} vs {target}')
                    ax.set_xlabel(feature)
                    ax.set_ylabel(target)

            plt.tight_layout()
            plt.savefig(f"{save_path}/feature_target_{feature}.png", dpi=300, bbox_inches='tight')
            plt.close()

    def plot_categorical_distributions(self, save_path: str = "eda_plots") -> None:
        """Plot distributions of categorical variables."""
        os.makedirs(save_path, exist_ok=True)

        for cat_feature in CATEGORICAL_FEATURES:
            if cat_feature not in self.train_df.columns:
                continue

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # Count plot
            sns.countplot(data=self.train_df, x=cat_feature, ax=ax1)
            ax1.set_title(f'Distribution of {cat_feature}')
            ax1.tick_params(axis='x', rotation=45)

            # Target means by category
            target_means = self.train_df.groupby(cat_feature)[self.target_cols].mean()
            target_means.plot(kind='bar', ax=ax2)
            ax2.set_title(f'Mean Target Values by {cat_feature}')
            ax2.tick_params(axis='x', rotation=45)
            ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

            plt.tight_layout()
            plt.savefig(f"{save_path}/categorical_{cat_feature}.png", dpi=300, bbox_inches='tight')
            plt.close()

    def analyze_outliers(self) -> Dict[str, Any]:
        """Analyze outliers in the dataset."""
        outlier_stats = {}

        for col in self.target_cols + TABULAR_FEATURES:
            if col not in self.train_df.columns:
                continue

            data = self.train_df[col]
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = ((data < lower_bound) | (data > upper_bound)).sum()
            outlier_percentage = (outliers / len(data)) * 100

            outlier_stats[col] = {
                'outlier_count': outliers,
                'outlier_percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }

        return outlier_stats

    def generate_report(self, save_path: str = "eda_report.md") -> None:
        """Generate comprehensive EDA report."""
        stats = self.basic_statistics()
        outliers = self.analyze_outliers()

        report = f"""# Biomass Prediction Dataset - EDA Report

## Dataset Overview
- **Training samples**: {stats['train_shape'][0]}
- **Training features**: {stats['train_shape'][1]}
"""

        if stats['test_shape']:
            report += f"- **Test samples**: {stats['test_shape'][0]}\n"

        report += f"""
## Target Variables Statistics
"""
        for target, target_stats in stats['target_stats'].items():
            report += f"""
### {target}
- **Mean**: {target_stats['mean']:.4f}
- **Std**: {target_stats['std']:.4f}
- **Min**: {target_stats['min']:.4f}
- **Max**: {target_stats['max']:.4f}
- **Skewness**: {target_stats['skewness']:.4f}
- **Kurtosis**: {target_stats['kurtosis']:.4f}
"""

        report += f"""
## Outlier Analysis
"""
        for col, outlier_info in outliers.items():
            report += f"""
### {col}
- **Outlier count**: {outlier_info['outlier_count']}
- **Outlier percentage**: {outlier_info['outlier_percentage']:.2f}%
- **Bounds**: [{outlier_info['lower_bound']:.4f}, {outlier_info['upper_bound']:.4f}]
"""

        with open(save_path, 'w') as f:
            f.write(report)

        print(f"EDA report saved to {save_path}")


class FeatureEngineer:
    """Advanced feature engineering for biomass prediction."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.original_features = TABULAR_FEATURES + CATEGORICAL_FEATURES

    def create_interaction_features(self) -> pd.DataFrame:
        """Create interaction features between numerical variables."""
        df = self.df.copy()

        # NDVI and Height interactions
        if 'Pre_GSHH_NDVI' in df.columns and 'Height_Ave_cm' in df.columns:
            df['ndvi_height_interaction'] = df['Pre_GSHH_NDVI'] * df['Height_Ave_cm']
            df['ndvi_height_ratio'] = df['Pre_GSHH_NDVI'] / (df['Height_Ave_cm'] + 1e-6)

        return df

    def create_polynomial_features(self, degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for numerical variables."""
        df = self.df.copy()

        for col in TABULAR_FEATURES:
            if col in df.columns:
                for d in range(2, degree + 1):
                    df[f'{col}_pow_{d}'] = df[col] ** d

        return df

    def create_binned_features(self, n_bins: int = 5) -> pd.DataFrame:
        """Create binned features for numerical variables."""
        df = self.df.copy()

        for col in TABULAR_FEATURES:
            if col in df.columns:
                df[f'{col}_binned'] = pd.qcut(df[col], q=n_bins, labels=False, duplicates='drop')

        return df

    def create_statistical_features(self) -> pd.DataFrame:
        """Create statistical features based on target relationships."""
        df = self.df.copy()

        # This would require grouped statistics - simplified version
        # In practice, you'd use cross-validation folds to avoid data leakage

        return df

    def create_domain_features(self) -> pd.DataFrame:
        """Create domain-specific features for agriculture."""
        df = self.df.copy()

        # NDVI categories (vegetation health)
        if 'Pre_GSHH_NDVI' in df.columns:
            df['ndvi_category'] = pd.cut(
                df['Pre_GSHH_NDVI'],
                bins=[-1, 0.2, 0.4, 0.6, 0.8, 1.0],
                labels=['very_low', 'low', 'moderate', 'high', 'very_high']
            )

        # Height categories
        if 'Height_Ave_cm' in df.columns:
            df['height_category'] = pd.cut(
                df['Height_Ave_cm'],
                bins=[0, 10, 30, 60, 100, float('inf')],
                labels=['very_short', 'short', 'medium', 'tall', 'very_tall']
            )

        # Biomass potential index (domain knowledge)
        if all(col in df.columns for col in ['Pre_GSHH_NDVI', 'Height_Ave_cm']):
            df['biomass_potential_index'] = df['Pre_GSHH_NDVI'] * np.log1p(df['Height_Ave_cm'])

        return df

    def apply_all_engineering(self) -> pd.DataFrame:
        """Apply all feature engineering techniques."""
        df = self.df.copy()

        # Apply transformations
        df = self.create_interaction_features()
        df = self.create_polynomial_features(degree=2)
        df = self.create_binned_features(n_bins=4)
        df = self.create_domain_features()

        # Remove any NaN values created during engineering
        df = df.fillna(0)

        return df


def run_complete_eda(train_df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None,
                    save_path: str = "eda_plots") -> Dict[str, Any]:
    """Run complete EDA pipeline."""

    # Initialize EDA
    eda = BiomassEDA(train_df, test_df)

    # Generate statistics
    stats = eda.basic_statistics()

    # Create visualizations
    eda.plot_target_distributions(save_path)
    eda.plot_correlation_matrix(save_path)
    eda.plot_feature_target_relationships(save_path)
    eda.plot_categorical_distributions(save_path)

    # Generate report
    eda.generate_report("eda_report.md")

    # Analyze outliers
    outliers = eda.analyze_outliers()

    return {
        'statistics': stats,
        'outliers': outliers,
        'eda_object': eda
    }


def apply_feature_engineering(train_df: pd.DataFrame, test_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Apply comprehensive feature engineering."""

    # Initialize feature engineer
    engineer = FeatureEngineer(train_df)

    # Apply engineering
    train_engineered = engineer.apply_all_engineering()

    test_engineered = None
    if test_df is not None:
        test_engineer = FeatureEngineer(test_df)
        test_engineered = test_engineer.apply_all_engineering()

    print(f"Original features: {len(engineer.original_features)}")
    print(f"Engineered features: {len(train_engineered.columns)}")
    print(f"New features created: {len(train_engineered.columns) - len(engineer.original_features)}")

    return train_engineered, test_engineered


if __name__ == "__main__":
    # Load data
    train_df = pd.read_csv(TRAIN_CSV)

    # Pivot to wide format
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Run EDA
    print("Running Exploratory Data Analysis...")
    eda_results = run_complete_eda(train_df)

    # Apply feature engineering
    print("\nApplying feature engineering...")
    train_engineered, _ = apply_feature_engineering(train_df)

    print("\nEDA and feature engineering completed!")
    print(f"Original shape: {train_df.shape}")
    print(f"Engineered shape: {train_engineered.shape}")