"""
Temporal feature engineering for biomass prediction.
Handles time-series aspects of agricultural data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class TemporalFeatureEngineer:
    """Engineer temporal features for biomass prediction."""

    def __init__(self, df: pd.DataFrame, date_column: Optional[str] = None):
        """
        Initialize temporal feature engineer.

        Args:
            df: Input dataframe
            date_column: Name of date/datetime column (if available)
        """
        self.df = df.copy()
        self.date_column = date_column
        self.temporal_features = []

    def add_seasonal_features(self, date_col: str = 'date') -> pd.DataFrame:
        """Add seasonal features based on date."""
        df = self.df.copy()

        if date_col not in df.columns:
            # Create synthetic date if not available
            df[date_col] = pd.date_range('2020-01-01', periods=len(df), freq='D')
            print(f"Created synthetic date column '{date_col}'")

        # Convert to datetime if not already
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

        # Extract temporal features
        df[f'{date_col}_month'] = df[date_col].dt.month
        df[f'{date_col}_day_of_year'] = df[date_col].dt.dayofyear
        df[f'{date_col}_week_of_year'] = df[date_col].dt.isocalendar().week
        df[f'{date_col}_quarter'] = df[date_col].dt.quarter

        # Seasonal indicators
        df[f'{date_col}_is_spring'] = df[date_col].dt.month.isin([3, 4, 5]).astype(int)
        df[f'{date_col}_is_summer'] = df[date_col].dt.month.isin([6, 7, 8]).astype(int)
        df[f'{date_col}_is_autumn'] = df[date_col].dt.month.isin([9, 10, 11]).astype(int)
        df[f'{date_col}_is_winter'] = df[date_col].dt.month.isin([12, 1, 2]).astype(int)

        # Agricultural seasons (Southern Hemisphere)
        df[f'{date_col}_is_growing_season'] = df[date_col].dt.month.isin([9, 10, 11, 12, 1, 2, 3]).astype(int)
        df[f'{date_col}_is_harvest_season'] = df[date_col].dt.month.isin([3, 4, 5]).astype(int)

        # Cyclical encoding for month
        df[f'{date_col}_month_sin'] = np.sin(2 * np.pi * df[f'{date_col}_month'] / 12)
        df[f'{date_col}_month_cos'] = np.cos(2 * np.pi * df[f'{date_col}_month'] / 12)

        # Cyclical encoding for day of year
        df[f'{date_col}_day_sin'] = np.sin(2 * np.pi * df[f'{date_col}_day_of_year'] / 365.25)
        df[f'{date_col}_day_cos'] = np.cos(2 * np.pi * df[f'{date_col}_day_of_year'] / 365.25)

        self.temporal_features.extend([
            f'{date_col}_month', f'{date_col}_day_of_year', f'{date_col}_week_of_year',
            f'{date_col}_quarter', f'{date_col}_is_spring', f'{date_col}_is_summer',
            f'{date_col}_is_autumn', f'{date_col}_is_winter', f'{date_col}_is_growing_season',
            f'{date_col}_is_harvest_season', f'{date_col}_month_sin', f'{date_col}_month_cos',
            f'{date_col}_day_sin', f'{date_col}_day_cos'
        ])

        return df

    def add_growth_stage_features(self, ndvi_col: str = 'Pre_GSHH_NDVI',
                                height_col: str = 'Height_Ave_cm') -> pd.DataFrame:
        """Add growth stage features based on NDVI and height."""
        df = self.df.copy()

        # NDVI-based growth stages
        ndvi_bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        ndvi_labels = ['very_low', 'low', 'moderate', 'high', 'very_high']
        df[f'{ndvi_col}_growth_stage'] = pd.cut(df[ndvi_col], bins=ndvi_bins,
                                              labels=ndvi_labels, include_lowest=True)

        # Height-based growth stages
        height_bins = [0, 10, 30, 60, 100, float('inf')]
        height_labels = ['seedling', 'vegetative', 'reproductive', 'maturity', 'senescence']
        df[f'{height_col}_growth_stage'] = pd.cut(df[height_col], bins=height_bins,
                                                labels=height_labels, include_lowest=True)

        # Combined growth index
        df['combined_growth_index'] = df[ndvi_col] * np.log1p(df[height_col])

        # Growth stage transitions (if temporal data available)
        if self.date_column and self.date_column in df.columns:
            df = df.sort_values([self.date_column, 'image_path'])
            df[f'{ndvi_col}_change_rate'] = df.groupby('image_path')[ndvi_col].pct_change()
            df[f'{height_col}_growth_rate'] = df.groupby('image_path')[height_col].pct_change()

        self.temporal_features.extend([
            f'{ndvi_col}_growth_stage', f'{height_col}_growth_stage',
            'combined_growth_index'
        ])

        if self.date_column and self.date_column in df.columns:
            self.temporal_features.extend([
                f'{ndvi_col}_change_rate', f'{height_col}_growth_rate'
            ])

        return df

    def add_climate_features(self, temp_col: Optional[str] = None,
                           rainfall_col: Optional[str] = None) -> pd.DataFrame:
        """Add climate-related features."""
        df = self.df.copy()

        # If climate data is available
        if temp_col and temp_col in df.columns:
            # Temperature-based features
            df[f'{temp_col}_normalized'] = (df[temp_col] - df[temp_col].mean()) / df[temp_col].std()
            df[f'{temp_col}_is_optimal'] = ((df[temp_col] >= 15) & (df[temp_col] <= 25)).astype(int)
            df[f'{temp_col}_stress'] = ((df[temp_col] < 10) | (df[temp_col] > 30)).astype(int)

            self.temporal_features.extend([
                f'{temp_col}_normalized', f'{temp_col}_is_optimal', f'{temp_col}_stress'
            ])

        if rainfall_col and rainfall_col in df.columns:
            # Rainfall-based features
            df[f'{rainfall_col}_normalized'] = (df[rainfall_col] - df[rainfall_col].mean()) / df[rainfall_col].std()
            df[f'{rainfall_col}_is_drought'] = (df[rainfall_col] < df[rainfall_col].quantile(0.2)).astype(int)
            df[f'{rainfall_col}_is_flood'] = (df[rainfall_col] > df[rainfall_col].quantile(0.8)).astype(int)

            self.temporal_features.extend([
                f'{rainfall_col}_normalized', f'{rainfall_col}_is_drought', f'{rainfall_col}_is_flood'
            ])

        return df

    def add_rolling_features(self, window_sizes: List[int] = [3, 7, 14]) -> pd.DataFrame:
        """Add rolling window features for time series data."""
        df = self.df.copy()

        if not self.date_column or self.date_column not in df.columns:
            return df

        # Sort by date and group identifier
        df = df.sort_values([self.date_column, 'image_path'])

        numeric_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm']

        for window in window_sizes:
            for col in numeric_cols:
                if col in df.columns:
                    # Rolling statistics
                    df[f'{col}_rolling_mean_{window}d'] = df.groupby('image_path')[col].rolling(window=window).mean()
                    df[f'{col}_rolling_std_{window}d'] = df.groupby('image_path')[col].rolling(window=window).std()
                    df[f'{col}_rolling_min_{window}d'] = df.groupby('image_path')[col].rolling(window=window).min()
                    df[f'{col}_rolling_max_{window}d'] = df.groupby('image_path')[col].rolling(window=window).max()

                    self.temporal_features.extend([
                        f'{col}_rolling_mean_{window}d', f'{col}_rolling_std_{window}d',
                        f'{col}_rolling_min_{window}d', f'{col}_rolling_max_{window}d'
                    ])

        return df

    def add_lag_features(self, lag_periods: List[int] = [1, 3, 7]) -> pd.DataFrame:
        """Add lag features for time series prediction."""
        df = self.df.copy()

        if not self.date_column or self.date_column not in df.columns:
            return df

        # Sort by date and group identifier
        df = df.sort_values([self.date_column, 'image_path'])

        numeric_cols = ['Pre_GSHH_NDVI', 'Height_Ave_cm']

        for lag in lag_periods:
            for col in numeric_cols:
                if col in df.columns:
                    df[f'{col}_lag_{lag}'] = df.groupby('image_path')[col].shift(lag)
                    df[f'{col}_lag_diff_{lag}'] = df[col] - df[f'{col}_lag_{lag}']

                    self.temporal_features.extend([
                        f'{col}_lag_{lag}', f'{col}_lag_diff_{lag}'
                    ])

        return df

    def add_seasonal_decomposition(self, period: int = 12) -> pd.DataFrame:
        """Add seasonal decomposition features."""
        df = self.df.copy()

        try:
            from statsmodels.tsa.seasonal import seasonal_decompose

            # Group by location and decompose each time series
            for name, group in df.groupby('image_path'):
                if len(group) >= 2 * period:  # Need enough data for decomposition
                    for col in ['Pre_GSHH_NDVI', 'Height_Ave_cm']:
                        if col in group.columns:
                            try:
                                decomposition = seasonal_decompose(group[col], model='additive', period=period)
                                df.loc[group.index, f'{col}_trend'] = decomposition.trend
                                df.loc[group.index, f'{col}_seasonal'] = decomposition.seasonal
                                df.loc[group.index, f'{col}_residual'] = decomposition.resid

                                self.temporal_features.extend([
                                    f'{col}_trend', f'{col}_seasonal', f'{col}_residual'
                                ])
                            except:
                                continue
        except ImportError:
            print("statsmodels not available for seasonal decomposition")

        return df

    def apply_all_temporal_features(self) -> pd.DataFrame:
        """Apply all temporal feature engineering techniques."""
        df = self.df.copy()

        # Add seasonal features
        df = self.add_seasonal_features()

        # Add growth stage features
        df = self.add_growth_stage_features()

        # Add climate features (if available)
        df = self.add_climate_features()

        # Add rolling features
        df = self.add_rolling_features()

        # Add lag features
        df = self.add_lag_features()

        # Add seasonal decomposition
        df = self.add_seasonal_decomposition()

        # Fill NaN values created by rolling/lag operations
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)

        print(f"Added {len(self.temporal_features)} temporal features")
        print(f"Original shape: {self.df.shape}, New shape: {df.shape}")

        return df

    def get_feature_importance(self) -> List[str]:
        """Get list of created temporal features."""
        return self.temporal_features.copy()


class BiomassTimeSeriesAnalyzer:
    """Analyze time series patterns in biomass data."""

    def __init__(self, df: pd.DataFrame, date_col: str = 'date', target_col: str = 'biomass'):
        self.df = df.copy()
        self.date_col = date_col
        self.target_col = target_col

    def analyze_seasonality(self) -> Dict[str, Any]:
        """Analyze seasonal patterns in biomass data."""
        results = {}

        if self.date_col not in self.df.columns:
            return results

        # Monthly patterns
        monthly_avg = self.df.groupby(self.df[self.date_col].dt.month)[self.target_col].mean()
        results['monthly_pattern'] = monthly_avg.to_dict()

        # Seasonal patterns
        seasonal_avg = self.df.groupby(self.df[self.date_col].dt.quarter)[self.target_col].mean()
        results['seasonal_pattern'] = seasonal_avg.to_dict()

        # Peak biomass periods
        peak_month = monthly_avg.idxmax()
        results['peak_biomass_month'] = peak_month

        return results

    def detect_anomalies(self, threshold: float = 2.0) -> pd.DataFrame:
        """Detect anomalous biomass measurements."""
        df = self.df.copy()

        # Calculate rolling statistics
        df['rolling_mean'] = df.groupby('image_path')[self.target_col].rolling(window=7).mean()
        df['rolling_std'] = df.groupby('image_path')[self.target_col].rolling(window=7).std()

        # Detect anomalies
        df['z_score'] = (df[self.target_col] - df['rolling_mean']) / df['rolling_std']
        df['is_anomaly'] = (df['z_score'].abs() > threshold).astype(int)

        return df

    def predict_trend(self, periods: int = 30) -> pd.DataFrame:
        """Predict biomass trends using simple extrapolation."""
        df = self.df.copy()

        try:
            from sklearn.linear_model import LinearRegression

            # Fit linear trend for each location
            for name, group in df.groupby('image_path'):
                if len(group) >= 5:  # Need minimum data points
                    X = np.arange(len(group)).reshape(-1, 1)
                    y = group[self.target_col].values

                    model = LinearRegression()
                    model.fit(X, y)

                    # Predict future trend
                    future_X = np.arange(len(group), len(group) + periods).reshape(-1, 1)
                    future_predictions = model.predict(future_X)

                    # Add predictions to dataframe
                    future_dates = pd.date_range(start=group[self.date_col].max(),
                                               periods=periods+1, freq='D')[1:]
                    future_df = pd.DataFrame({
                        self.date_col: future_dates,
                        'image_path': name,
                        f'{self.target_col}_predicted': future_predictions
                    })

                    df = pd.concat([df, future_df], ignore_index=True)

        except ImportError:
            print("scikit-learn not available for trend prediction")

        return df


def create_temporal_features_pipeline(df: pd.DataFrame,
                                    date_column: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Create comprehensive temporal features pipeline."""

    # Initialize temporal feature engineer
    temporal_engineer = TemporalFeatureEngineer(df, date_column)

    # Apply all temporal features
    df_with_temporal = temporal_engineer.apply_all_temporal_features()

    # Get list of created features
    temporal_features = temporal_engineer.get_feature_importance()

    return df_with_temporal, temporal_features


if __name__ == "__main__":
    # Example usage
    # Load data
    train_df = pd.read_csv('train.csv')

    # Pivot to wide format
    train_df = train_df.pivot_table(
        index=['image_path', 'Pre_GSHH_NDVI', 'Height_Ave_cm', 'State', 'Species'],
        columns='target_name', values='target', aggfunc='first'
    ).reset_index()

    # Create temporal features
    train_with_temporal, temporal_feature_list = create_temporal_features_pipeline(
        train_df, date_column=None  # No date column available
    )

    print(f"Created {len(temporal_feature_list)} temporal features")
    print("Sample temporal features:", temporal_feature_list[:10])

    # Time series analysis
    analyzer = BiomassTimeSeriesAnalyzer(train_df, target_col='Dry_Total_g')
    seasonality = analyzer.analyze_seasonality()
    print("Seasonal patterns:", seasonality)

    print("Temporal feature engineering completed!")