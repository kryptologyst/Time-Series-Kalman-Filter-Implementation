"""
Synthetic Time Series Data Generator

This module provides comprehensive functionality for generating realistic
synthetic time series data with various patterns including trends, seasonality,
noise, and anomalies.
"""

from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class TrendType(Enum):
    """Types of trend patterns."""
    LINEAR = "linear"
    QUADRATIC = "quadratic"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    NONE = "none"


class SeasonalityType(Enum):
    """Types of seasonality patterns."""
    SINE = "sine"
    COSINE = "cosine"
    TRIANGULAR = "triangular"
    SAWTOOTH = "sawtooth"
    NONE = "none"


class NoiseType(Enum):
    """Types of noise patterns."""
    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    EXPONENTIAL = "exponential"
    STUDENT_T = "student_t"
    NONE = "none"


@dataclass
class TimeSeriesConfig:
    """Configuration for synthetic time series generation."""
    # Basic parameters
    length: int = 1000
    start_date: str = "2020-01-01"
    freq: str = "D"
    
    # Trend parameters
    trend_type: TrendType = TrendType.LINEAR
    trend_strength: float = 1.0
    trend_slope: float = 0.01
    
    # Seasonality parameters
    seasonality_type: SeasonalityType = SeasonalityType.SINE
    seasonality_strength: float = 2.0
    seasonality_period: int = 365
    seasonality_phase: float = 0.0
    
    # Noise parameters
    noise_type: NoiseType = NoiseType.GAUSSIAN
    noise_level: float = 1.0
    noise_scale: float = 1.0
    
    # Anomaly parameters
    anomaly_probability: float = 0.02
    anomaly_magnitude: float = 3.0
    anomaly_type: str = "outlier"
    
    # Random seed
    random_seed: Optional[int] = 42


class SyntheticDataGenerator:
    """
    Generator for synthetic time series data with various patterns.
    
    This class provides methods to generate realistic time series data
    with configurable trends, seasonality, noise, and anomalies.
    """
    
    def __init__(self, config: Optional[TimeSeriesConfig] = None):
        """
        Initialize the synthetic data generator.
        
        Args:
            config: Configuration object for data generation
        """
        self.config = config or TimeSeriesConfig()
        self._rng = np.random.RandomState(self.config.random_seed)
        logger.info(f"Initialized synthetic data generator with config: {self.config}")
    
    def generate_time_index(self) -> pd.DatetimeIndex:
        """
        Generate time index for the time series.
        
        Returns:
            DatetimeIndex for the time series
        """
        return pd.date_range(
            start=self.config.start_date,
            periods=self.config.length,
            freq=self.config.freq
        )
    
    def generate_trend(self, time_index: pd.DatetimeIndex) -> np.ndarray:
        """
        Generate trend component.
        
        Args:
            time_index: Time index for the series
            
        Returns:
            Array of trend values
        """
        n = len(time_index)
        t = np.arange(n)
        
        if self.config.trend_type == TrendType.LINEAR:
            trend = self.config.trend_slope * t
        elif self.config.trend_type == TrendType.QUADRATIC:
            trend = self.config.trend_slope * t**2
        elif self.config.trend_type == TrendType.EXPONENTIAL:
            trend = np.exp(self.config.trend_slope * t)
        elif self.config.trend_type == TrendType.LOGARITHMIC:
            trend = np.log(1 + self.config.trend_slope * t)
        else:  # NONE
            trend = np.zeros(n)
        
        return self.config.trend_strength * trend
    
    def generate_seasonality(self, time_index: pd.DatetimeIndex) -> np.ndarray:
        """
        Generate seasonality component.
        
        Args:
            time_index: Time index for the series
            
        Returns:
            Array of seasonality values
        """
        n = len(time_index)
        t = np.arange(n)
        
        if self.config.seasonality_type == SeasonalityType.NONE:
            return np.zeros(n)
        
        # Convert period to angular frequency
        omega = 2 * np.pi / self.config.seasonality_period
        
        if self.config.seasonality_type == SeasonalityType.SINE:
            seasonality = np.sin(omega * t + self.config.seasonality_phase)
        elif self.config.seasonality_type == SeasonalityType.COSINE:
            seasonality = np.cos(omega * t + self.config.seasonality_phase)
        elif self.config.seasonality_type == SeasonalityType.TRIANGULAR:
            # Triangular wave
            phase = (omega * t + self.config.seasonality_phase) % (2 * np.pi)
            seasonality = 2 * np.abs(phase / np.pi - 1) - 1
        elif self.config.seasonality_type == SeasonalityType.SAWTOOTH:
            # Sawtooth wave
            phase = (omega * t + self.config.seasonality_phase) % (2 * np.pi)
            seasonality = phase / np.pi - 1
        else:
            seasonality = np.zeros(n)
        
        return self.config.seasonality_strength * seasonality
    
    def generate_noise(self, n: int) -> np.ndarray:
        """
        Generate noise component.
        
        Args:
            n: Length of the series
            
        Returns:
            Array of noise values
        """
        if self.config.noise_type == NoiseType.NONE:
            return np.zeros(n)
        
        if self.config.noise_type == NoiseType.GAUSSIAN:
            noise = self._rng.normal(0, self.config.noise_scale, n)
        elif self.config.noise_type == NoiseType.UNIFORM:
            noise = self._rng.uniform(-self.config.noise_scale, self.config.noise_scale, n)
        elif self.config.noise_type == NoiseType.EXPONENTIAL:
            noise = self._rng.exponential(self.config.noise_scale, n)
            noise = noise - self.config.noise_scale  # Center around 0
        elif self.config.noise_type == NoiseType.STUDENT_T:
            noise = self._rng.standard_t(df=3, size=n) * self.config.noise_scale
        else:
            noise = np.zeros(n)
        
        return self.config.noise_level * noise
    
    def generate_anomalies(self, n: int) -> np.ndarray:
        """
        Generate anomaly mask and values.
        
        Args:
            n: Length of the series
            
        Returns:
            Array of anomaly values (0 for normal, anomaly value for anomalies)
        """
        if self.config.anomaly_probability <= 0:
            return np.zeros(n)
        
        # Generate anomaly mask
        anomaly_mask = self._rng.random(n) < self.config.anomaly_probability
        
        # Generate anomaly values
        anomalies = np.zeros(n)
        anomaly_indices = np.where(anomaly_mask)[0]
        
        if len(anomaly_indices) > 0:
            if self.config.anomaly_type == "outlier":
                # Random outliers
                anomaly_values = self._rng.normal(0, self.config.anomaly_magnitude, len(anomaly_indices))
            elif self.config.anomaly_type == "spike":
                # Positive spikes
                anomaly_values = self.config.anomaly_magnitude * np.abs(self._rng.normal(0, 1, len(anomaly_indices)))
            elif self.config.anomaly_type == "drop":
                # Negative drops
                anomaly_values = -self.config.anomaly_magnitude * np.abs(self._rng.normal(0, 1, len(anomaly_indices)))
            else:
                anomaly_values = np.zeros(len(anomaly_indices))
            
            anomalies[anomaly_indices] = anomaly_values
        
        return anomalies
    
    def generate_series(self) -> Tuple[pd.Series, Dict[str, np.ndarray]]:
        """
        Generate complete synthetic time series.
        
        Returns:
            Tuple of (complete_series, components_dict)
        """
        # Generate time index
        time_index = self.generate_time_index()
        
        # Generate components
        trend = self.generate_trend(time_index)
        seasonality = self.generate_seasonality(time_index)
        noise = self.generate_noise(len(time_index))
        anomalies = self.generate_anomalies(len(time_index))
        
        # Combine components
        clean_series = trend + seasonality + noise
        noisy_series = clean_series + anomalies
        
        # Create pandas Series
        series = pd.Series(noisy_series, index=time_index, name="synthetic_data")
        
        # Store components
        components = {
            "trend": trend,
            "seasonality": seasonality,
            "noise": noise,
            "anomalies": anomalies,
            "clean": clean_series,
            "noisy": noisy_series
        }
        
        logger.info(f"Generated synthetic series with {len(series)} points")
        logger.info(f"Components: trend={self.config.trend_type.value}, "
                   f"seasonality={self.config.seasonality_type.value}, "
                   f"noise={self.config.noise_type.value}")
        
        return series, components
    
    def generate_multiple_series(self, n_series: int, 
                                configs: Optional[List[TimeSeriesConfig]] = None) -> Dict[str, pd.Series]:
        """
        Generate multiple synthetic time series.
        
        Args:
            n_series: Number of series to generate
            configs: List of configurations for each series
            
        Returns:
            Dictionary mapping series names to pandas Series
        """
        if configs is None:
            configs = [self.config] * n_series
        
        if len(configs) != n_series:
            raise ValueError("Number of configs must match number of series")
        
        series_dict = {}
        
        for i, config in enumerate(configs):
            # Temporarily update config
            original_config = self.config
            self.config = config
            
            # Generate series
            series, _ = self.generate_series()
            series_dict[f"series_{i+1}"] = series
            
            # Restore original config
            self.config = original_config
        
        logger.info(f"Generated {n_series} synthetic time series")
        return series_dict


def create_sample_configs() -> List[TimeSeriesConfig]:
    """
    Create sample configurations for different types of time series.
    
    Returns:
        List of TimeSeriesConfig objects
    """
    configs = [
        # Linear trend with seasonal pattern
        TimeSeriesConfig(
            length=1000,
            trend_type=TrendType.LINEAR,
            trend_strength=2.0,
            trend_slope=0.01,
            seasonality_type=SeasonalityType.SINE,
            seasonality_strength=3.0,
            seasonality_period=365,
            noise_type=NoiseType.GAUSSIAN,
            noise_level=1.0,
            anomaly_probability=0.01
        ),
        
        # Exponential growth with quarterly seasonality
        TimeSeriesConfig(
            length=800,
            trend_type=TrendType.EXPONENTIAL,
            trend_strength=1.0,
            trend_slope=0.005,
            seasonality_type=SeasonalityType.COSINE,
            seasonality_strength=2.0,
            seasonality_period=90,
            noise_type=NoiseType.GAUSSIAN,
            noise_level=0.5,
            anomaly_probability=0.02
        ),
        
        # Quadratic trend with multiple seasonalities
        TimeSeriesConfig(
            length=1200,
            trend_type=TrendType.QUADRATIC,
            trend_strength=1.5,
            trend_slope=0.0001,
            seasonality_type=SeasonalityType.SINE,
            seasonality_strength=2.5,
            seasonality_period=30,
            noise_type=NoiseType.STUDENT_T,
            noise_level=1.2,
            anomaly_probability=0.015
        ),
        
        # No trend, pure seasonal with high noise
        TimeSeriesConfig(
            length=600,
            trend_type=TrendType.NONE,
            seasonality_type=SeasonalityType.TRIANGULAR,
            seasonality_strength=4.0,
            seasonality_period=7,
            noise_type=NoiseType.GAUSSIAN,
            noise_level=2.0,
            anomaly_probability=0.03
        )
    ]
    
    return configs


def generate_realistic_datasets() -> Dict[str, Tuple[pd.Series, Dict[str, np.ndarray]]]:
    """
    Generate realistic synthetic datasets for different domains.
    
    Returns:
        Dictionary mapping dataset names to (series, components) tuples
    """
    datasets = {}
    
    # Stock price simulation
    stock_config = TimeSeriesConfig(
        length=1000,
        trend_type=TrendType.EXPONENTIAL,
        trend_strength=1.0,
        trend_slope=0.002,
        seasonality_type=SeasonalityType.SINE,
        seasonality_strength=0.5,
        seasonality_period=252,  # Annual cycle
        noise_type=NoiseType.STUDENT_T,
        noise_level=2.0,
        anomaly_probability=0.05,
        anomaly_magnitude=5.0,
        random_seed=123
    )
    
    generator = SyntheticDataGenerator(stock_config)
    datasets["stock_prices"] = generator.generate_series()
    
    # Energy consumption simulation
    energy_config = TimeSeriesConfig(
        length=8760,  # Hourly data for a year
        trend_type=TrendType.LINEAR,
        trend_strength=0.1,
        trend_slope=0.0001,
        seasonality_type=SeasonalityType.SINE,
        seasonality_strength=10.0,
        seasonality_period=24,  # Daily cycle
        noise_type=NoiseType.GAUSSIAN,
        noise_level=2.0,
        anomaly_probability=0.01,
        random_seed=456
    )
    
    generator = SyntheticDataGenerator(energy_config)
    datasets["energy_consumption"] = generator.generate_series()
    
    # Temperature simulation
    temp_config = TimeSeriesConfig(
        length=365,
        trend_type=TrendType.LINEAR,
        trend_strength=0.5,
        trend_slope=0.001,
        seasonality_type=SeasonalityType.SINE,
        seasonality_strength=15.0,
        seasonality_period=365,  # Annual cycle
        noise_type=NoiseType.GAUSSIAN,
        noise_level=3.0,
        anomaly_probability=0.02,
        random_seed=789
    )
    
    generator = SyntheticDataGenerator(temp_config)
    datasets["temperature"] = generator.generate_series()
    
    logger.info(f"Generated {len(datasets)} realistic synthetic datasets")
    return datasets
