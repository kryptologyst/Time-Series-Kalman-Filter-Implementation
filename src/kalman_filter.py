"""
Enhanced Kalman Filter Implementation for Time Series Analysis

This module provides a comprehensive implementation of the Kalman Filter algorithm
for time series smoothing, forecasting, and state estimation.
"""

from typing import Optional, Tuple, Union, List
import numpy as np
import pandas as pd
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class KalmanConfig:
    """Configuration class for Kalman Filter parameters."""
    process_noise: float = 1e-5
    measurement_noise: float = 1.0
    initial_state: Optional[float] = None
    initial_covariance: float = 1.0
    state_transition: float = 1.0
    control_input: float = 0.0
    observation_matrix: float = 1.0


class KalmanFilter:
    """
    Enhanced Kalman Filter implementation for time series analysis.
    
    This class provides a robust implementation of the Kalman Filter algorithm
    with support for 1D and multi-dimensional state estimation, forecasting,
    and uncertainty quantification.
    
    Attributes:
        config (KalmanConfig): Configuration parameters for the filter
        state_history (List[float]): History of estimated states
        covariance_history (List[float]): History of state covariances
        innovation_history (List[float]): History of innovations (residuals)
        kalman_gain_history (List[float]): History of Kalman gains
    """
    
    def __init__(self, config: Optional[KalmanConfig] = None):
        """
        Initialize the Kalman Filter.
        
        Args:
            config: Configuration object with filter parameters. If None,
                   default configuration is used.
        """
        self.config = config or KalmanConfig()
        self.reset()
    
    def reset(self) -> None:
        """Reset the filter to initial state."""
        self.state_history: List[float] = []
        self.covariance_history: List[float] = []
        self.innovation_history: List[float] = []
        self.kalman_gain_history: List[float] = []
        self._initialized = False
    
    def _initialize(self, first_observation: float) -> None:
        """
        Initialize the filter with the first observation.
        
        Args:
            first_observation: The first measurement value
        """
        if self.config.initial_state is not None:
            self._state = self.config.initial_state
        else:
            self._state = first_observation
        
        self._covariance = self.config.initial_covariance
        self._initialized = True
        logger.info(f"Kalman filter initialized with state: {self._state}")
    
    def predict(self) -> Tuple[float, float]:
        """
        Predict the next state and covariance.
        
        Returns:
            Tuple of (predicted_state, predicted_covariance)
        """
        if not self._initialized:
            raise RuntimeError("Filter not initialized. Call filter() with data first.")
        
        # State prediction: x_pred = F * x + B * u
        predicted_state = (self.config.state_transition * self._state + 
                          self.config.control_input)
        
        # Covariance prediction: P_pred = F * P * F^T + Q
        predicted_covariance = (self.config.state_transition * self._covariance * 
                               self.config.state_transition + 
                               self.config.process_noise)
        
        return predicted_state, predicted_covariance
    
    def update(self, observation: float) -> Tuple[float, float, float, float]:
        """
        Update the state estimate with a new observation.
        
        Args:
            observation: New measurement value
            
        Returns:
            Tuple of (updated_state, updated_covariance, innovation, kalman_gain)
        """
        if not self._initialized:
            self._initialize(observation)
            self.state_history.append(self._state)
            self.covariance_history.append(self._covariance)
            self.innovation_history.append(0.0)
            self.kalman_gain_history.append(0.0)
            return self._state, self._covariance, 0.0, 0.0
        
        # Predict step
        predicted_state, predicted_covariance = self.predict()
        
        # Innovation (residual): y = z - H * x_pred
        innovation = observation - self.config.observation_matrix * predicted_state
        
        # Innovation covariance: S = H * P_pred * H^T + R
        innovation_covariance = (self.config.observation_matrix * predicted_covariance * 
                                self.config.observation_matrix + 
                                self.config.measurement_noise)
        
        # Kalman gain: K = P_pred * H^T * S^(-1)
        kalman_gain = (predicted_covariance * self.config.observation_matrix / 
                      innovation_covariance)
        
        # State update: x = x_pred + K * y
        updated_state = predicted_state + kalman_gain * innovation
        
        # Covariance update: P = (I - K * H) * P_pred
        updated_covariance = ((1 - kalman_gain * self.config.observation_matrix) * 
                             predicted_covariance)
        
        # Update internal state
        self._state = updated_state
        self._covariance = updated_covariance
        
        # Store history
        self.state_history.append(updated_state)
        self.covariance_history.append(updated_covariance)
        self.innovation_history.append(innovation)
        self.kalman_gain_history.append(kalman_gain)
        
        return updated_state, updated_covariance, innovation, kalman_gain
    
    def filter(self, observations: Union[np.ndarray, List[float], pd.Series]) -> np.ndarray:
        """
        Apply Kalman filter to a sequence of observations.
        
        Args:
            observations: Array-like sequence of measurements
            
        Returns:
            Array of filtered state estimates
        """
        if isinstance(observations, pd.Series):
            observations = observations.values
        
        observations = np.asarray(observations)
        self.reset()
        
        logger.info(f"Processing {len(observations)} observations")
        
        for obs in observations:
            self.update(obs)
        
        return np.array(self.state_history)
    
    def forecast(self, steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forecast future states and uncertainties.
        
        Args:
            steps: Number of steps to forecast ahead
            
        Returns:
            Tuple of (forecasted_states, forecasted_uncertainties)
        """
        if not self._initialized:
            raise RuntimeError("Filter not initialized. Call filter() with data first.")
        
        forecasts = []
        uncertainties = []
        
        current_state = self._state
        current_covariance = self._covariance
        
        for _ in range(steps):
            # Predict next state
            predicted_state = (self.config.state_transition * current_state + 
                              self.config.control_input)
            predicted_covariance = (self.config.state_transition * current_covariance * 
                                   self.config.state_transition + 
                                   self.config.process_noise)
            
            forecasts.append(predicted_state)
            uncertainties.append(predicted_covariance)
            
            current_state = predicted_state
            current_covariance = predicted_covariance
        
        return np.array(forecasts), np.array(uncertainties)
    
    def get_confidence_intervals(self, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate confidence intervals for the state estimates.
        
        Args:
            alpha: Significance level (default: 0.05 for 95% confidence)
            
        Returns:
            Tuple of (lower_bounds, upper_bounds)
        """
        if not self.state_history:
            raise RuntimeError("No filtering history available")
        
        z_score = 1.96 if alpha == 0.05 else 2.576 if alpha == 0.01 else 1.645
        
        states = np.array(self.state_history)
        covariances = np.array(self.covariance_history)
        std_errors = np.sqrt(covariances)
        
        lower_bounds = states - z_score * std_errors
        upper_bounds = states + z_score * std_errors
        
        return lower_bounds, upper_bounds
    
    def get_metrics(self) -> dict:
        """
        Calculate performance metrics for the filter.
        
        Returns:
            Dictionary containing various performance metrics
        """
        if len(self.innovation_history) < 2:
            return {}
        
        innovations = np.array(self.innovation_history[1:])  # Skip first (initialization)
        
        metrics = {
            'mean_innovation': np.mean(innovations),
            'innovation_std': np.std(innovations),
            'innovation_variance': np.var(innovations),
            'mean_absolute_innovation': np.mean(np.abs(innovations)),
            'innovation_skewness': self._calculate_skewness(innovations),
            'innovation_kurtosis': self._calculate_kurtosis(innovations),
            'theoretical_variance': self.config.measurement_noise,
            'innovation_test_statistic': np.sum(innovations**2) / self.config.measurement_noise
        }
        
        return metrics
    
    @staticmethod
    def _calculate_skewness(data: np.ndarray) -> float:
        """Calculate skewness of the data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 3)
    
    @staticmethod
    def _calculate_kurtosis(data: np.ndarray) -> float:
        """Calculate kurtosis of the data."""
        mean = np.mean(data)
        std = np.std(data)
        if std == 0:
            return 0.0
        return np.mean(((data - mean) / std) ** 4) - 3


class AdaptiveKalmanFilter(KalmanFilter):
    """
    Adaptive Kalman Filter that adjusts noise parameters based on innovation statistics.
    
    This implementation automatically adjusts the process and measurement noise
    parameters based on the innovation sequence to improve filter performance.
    """
    
    def __init__(self, config: Optional[KalmanConfig] = None, 
                 adaptation_rate: float = 0.01,
                 min_noise: float = 1e-6,
                 max_noise: float = 10.0):
        """
        Initialize the Adaptive Kalman Filter.
        
        Args:
            config: Configuration object with filter parameters
            adaptation_rate: Rate of adaptation for noise parameters
            min_noise: Minimum allowed noise value
            max_noise: Maximum allowed noise value
        """
        super().__init__(config)
        self.adaptation_rate = adaptation_rate
        self.min_noise = min_noise
        self.max_noise = max_noise
        self._original_process_noise = self.config.process_noise
        self._original_measurement_noise = self.config.measurement_noise
    
    def update(self, observation: float) -> Tuple[float, float, float, float]:
        """
        Update with adaptive noise parameter adjustment.
        
        Args:
            observation: New measurement value
            
        Returns:
            Tuple of (updated_state, updated_covariance, innovation, kalman_gain)
        """
        # Perform standard update
        result = super().update(observation)
        
        # Adapt noise parameters if we have enough history
        if len(self.innovation_history) > 10:
            self._adapt_noise_parameters()
        
        return result
    
    def _adapt_noise_parameters(self) -> None:
        """Adapt noise parameters based on innovation statistics."""
        if len(self.innovation_history) < 10:
            return
        
        recent_innovations = np.array(self.innovation_history[-10:])
        innovation_variance = np.var(recent_innovations)
        
        # Adapt measurement noise based on innovation variance
        target_measurement_noise = innovation_variance
        self.config.measurement_noise = np.clip(
            (1 - self.adaptation_rate) * self.config.measurement_noise + 
            self.adaptation_rate * target_measurement_noise,
            self.min_noise, self.max_noise
        )
        
        # Adapt process noise based on innovation magnitude
        innovation_magnitude = np.mean(np.abs(recent_innovations))
        target_process_noise = innovation_magnitude * 0.1
        self.config.process_noise = np.clip(
            (1 - self.adaptation_rate) * self.config.process_noise + 
            self.adaptation_rate * target_process_noise,
            self.min_noise, self.max_noise
        )
        
        logger.debug(f"Adapted noise parameters - Process: {self.config.process_noise:.6f}, "
                    f"Measurement: {self.config.measurement_noise:.6f}")


def create_kalman_filter(filter_type: str = "standard", **kwargs) -> Union[KalmanFilter, AdaptiveKalmanFilter]:
    """
    Factory function to create Kalman filter instances.
    
    Args:
        filter_type: Type of filter ("standard" or "adaptive")
        **kwargs: Additional arguments passed to filter constructor
        
    Returns:
        Kalman filter instance
    """
    config = KalmanConfig(**{k: v for k, v in kwargs.items() 
                            if k in ['process_noise', 'measurement_noise', 'initial_state', 
                                   'initial_covariance', 'state_transition', 'control_input', 
                                   'observation_matrix']})
    
    if filter_type == "adaptive":
        return AdaptiveKalmanFilter(config, **{k: v for k, v in kwargs.items() 
                                             if k in ['adaptation_rate', 'min_noise', 'max_noise']})
    else:
        return KalmanFilter(config)
