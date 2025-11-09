"""
Advanced Time Series Analysis Methods

This module provides implementations of state-of-the-art time series analysis
methods including ARIMA, Prophet, LSTM, anomaly detection, and probabilistic forecasting.
"""

from typing import Optional, Tuple, List, Dict, Any, Union
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
import logging
from dataclasses import dataclass
from enum import Enum

# Time series libraries
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logging.warning("statsmodels not available. ARIMA methods will be disabled.")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logging.warning("prophet not available. Prophet methods will be disabled.")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logging.warning("torch not available. LSTM methods will be disabled.")

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("sklearn not available. Anomaly detection methods will be disabled.")

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Types of time series models."""
    ARIMA = "arima"
    PROPHET = "prophet"
    LSTM = "lstm"
    KALMAN = "kalman"


@dataclass
class ForecastResult:
    """Container for forecast results."""
    predictions: np.ndarray
    confidence_intervals: Optional[Tuple[np.ndarray, np.ndarray]] = None
    model_info: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, float]] = None


class BaseTimeSeriesModel(ABC):
    """Abstract base class for time series models."""
    
    @abstractmethod
    def fit(self, data: Union[np.ndarray, pd.Series]) -> 'BaseTimeSeriesModel':
        """Fit the model to the data."""
        pass
    
    @abstractmethod
    def predict(self, steps: int) -> ForecastResult:
        """Make predictions for future steps."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the fitted model."""
        pass


class ARIMAModel(BaseTimeSeriesModel):
    """
    ARIMA model implementation with automatic parameter selection.
    """
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None,
                 seasonal_order: Optional[Tuple[int, int, int, int]] = None,
                 auto_select: bool = True):
        """
        Initialize ARIMA model.
        
        Args:
            order: (p, d, q) order for ARIMA
            seasonal_order: (P, D, Q, s) seasonal order
            auto_select: Whether to automatically select parameters
        """
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels is required for ARIMA model")
        
        self.order = order
        self.seasonal_order = seasonal_order
        self.auto_select = auto_select
        self.model = None
        self.fitted_model = None
        self.data = None
        
    def _check_stationarity(self, data: np.ndarray) -> bool:
        """Check if data is stationary using Augmented Dickey-Fuller test."""
        result = adfuller(data)
        return result[1] < 0.05  # p-value < 0.05 means stationary
    
    def _auto_select_order(self, data: np.ndarray) -> Tuple[int, int, int]:
        """Automatically select ARIMA order using AIC."""
        from statsmodels.tsa.arima.model import ARIMA
        from itertools import product
        
        best_aic = float('inf')
        best_order = (1, 1, 1)
        
        # Search space for p, d, q
        p_values = range(0, 4)
        d_values = range(0, 3)
        q_values = range(0, 4)
        
        for p, d, q in product(p_values, d_values, q_values):
            try:
                model = ARIMA(data, order=(p, d, q))
                fitted_model = model.fit()
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_order = (p, d, q)
            except:
                continue
        
        logger.info(f"Auto-selected ARIMA order: {best_order} with AIC: {best_aic}")
        return best_order
    
    def fit(self, data: Union[np.ndarray, pd.Series]) -> 'ARIMAModel':
        """Fit ARIMA model to data."""
        if isinstance(data, pd.Series):
            data = data.values
        
        self.data = data
        
        if self.auto_select and self.order is None:
            self.order = self._auto_select_order(data)
        
        if self.order is None:
            self.order = (1, 1, 1)  # Default order
        
        self.model = ARIMA(data, order=self.order, seasonal_order=self.seasonal_order)
        self.fitted_model = self.model.fit()
        
        logger.info(f"Fitted ARIMA{self.order} model")
        return self
    
    def predict(self, steps: int) -> ForecastResult:
        """Make predictions."""
        if self.fitted_model is None:
            raise RuntimeError("Model must be fitted before making predictions")
        
        forecast = self.fitted_model.forecast(steps=steps)
        conf_int = self.fitted_model.get_forecast(steps=steps).conf_int()
        
        return ForecastResult(
            predictions=forecast.values,
            confidence_intervals=(conf_int.iloc[:, 0].values, conf_int.iloc[:, 1].values),
            model_info=self.get_model_info()
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if self.fitted_model is None:
            return {}
        
        return {
            "model_type": "ARIMA",
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "aic": self.fitted_model.aic,
            "bic": self.fitted_model.bic,
            "log_likelihood": self.fitted_model.llf,
            "parameters": self.fitted_model.params.to_dict()
        }


class ProphetModel(BaseTimeSeriesModel):
    """
    Facebook Prophet model implementation.
    """
    
    def __init__(self, **prophet_params):
        """
        Initialize Prophet model.
        
        Args:
            **prophet_params: Parameters passed to Prophet constructor
        """
        if not PROPHET_AVAILABLE:
            raise ImportError("prophet is required for Prophet model")
        
        self.prophet_params = prophet_params
        self.model = None
        self.data = None
        
    def fit(self, data: Union[np.ndarray, pd.Series]) -> 'ProphetModel':
        """Fit Prophet model to data."""
        if isinstance(data, pd.Series):
            df = pd.DataFrame({
                'ds': data.index,
                'y': data.values
            })
        else:
            df = pd.DataFrame({
                'ds': pd.date_range(start='2020-01-01', periods=len(data), freq='D'),
                'y': data
            })
        
        self.data = df
        self.model = Prophet(**self.prophet_params)
        self.model.fit(df)
        
        logger.info("Fitted Prophet model")
        return self
    
    def predict(self, steps: int) -> ForecastResult:
        """Make predictions."""
        if self.model is None:
            raise RuntimeError("Model must be fitted before making predictions")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=steps)
        forecast = self.model.predict(future)
        
        # Extract predictions for future periods
        future_predictions = forecast['yhat'].tail(steps).values
        future_lower = forecast['yhat_lower'].tail(steps).values
        future_upper = forecast['yhat_upper'].tail(steps).values
        
        return ForecastResult(
            predictions=future_predictions,
            confidence_intervals=(future_lower, future_upper),
            model_info=self.get_model_info()
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if self.model is None:
            return {}
        
        return {
            "model_type": "Prophet",
            "parameters": self.prophet_params,
            "components": list(self.model.component_modes.keys()) if hasattr(self.model, 'component_modes') else []
        }


class LSTMModel(BaseTimeSeriesModel):
    """
    LSTM neural network model for time series forecasting.
    """
    
    def __init__(self, sequence_length: int = 10, hidden_size: int = 50,
                 num_layers: int = 2, dropout: float = 0.2, learning_rate: float = 0.001,
                 epochs: int = 100, batch_size: int = 32):
        """
        Initialize LSTM model.
        
        Args:
            sequence_length: Length of input sequences
            hidden_size: Size of LSTM hidden layers
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate for optimization
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for LSTM model")
        
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.model = None
        self.scaler = StandardScaler()
        self.data = None
        self.training_losses = []
        
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training."""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length)])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)
    
    def _build_model(self) -> nn.Module:
        """Build LSTM model architecture."""
        class LSTMModel(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout):
                super(LSTMModel, self).__init__()
                self.hidden_size = hidden_size
                self.num_layers = num_layers
                
                self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                                   batch_first=True, dropout=dropout)
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_size, 1)
                
            def forward(self, x):
                h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
                
                out, _ = self.lstm(x, (h0, c0))
                out = self.dropout(out[:, -1, :])
                out = self.fc(out)
                return out
        
        return LSTMModel(1, self.hidden_size, self.num_layers, self.dropout)
    
    def fit(self, data: Union[np.ndarray, pd.Series]) -> 'LSTMModel':
        """Fit LSTM model to data."""
        if isinstance(data, pd.Series):
            data = data.values
        
        self.data = data
        
        # Normalize data
        data_scaled = self.scaler.fit_transform(data.reshape(-1, 1)).flatten()
        
        # Create sequences
        X, y = self._create_sequences(data_scaled)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).unsqueeze(-1)
        y_tensor = torch.FloatTensor(y).unsqueeze(-1)
        
        # Create data loader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Build and train model
        self.model = self._build_model()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(dataloader)
            self.training_losses.append(avg_loss)
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {avg_loss:.6f}")
        
        logger.info("Fitted LSTM model")
        return self
    
    def predict(self, steps: int) -> ForecastResult:
        """Make predictions."""
        if self.model is None:
            raise RuntimeError("Model must be fitted before making predictions")
        
        self.model.eval()
        predictions = []
        
        # Use last sequence_length points as starting point
        last_sequence = self.data[-self.sequence_length:].copy()
        last_sequence_scaled = self.scaler.transform(last_sequence.reshape(-1, 1)).flatten()
        
        with torch.no_grad():
            for _ in range(steps):
                # Prepare input
                input_seq = torch.FloatTensor(last_sequence_scaled[-self.sequence_length:]).unsqueeze(0).unsqueeze(-1)
                
                # Make prediction
                pred = self.model(input_seq)
                pred_value = pred.item()
                
                # Update sequence
                last_sequence_scaled = np.append(last_sequence_scaled, pred_value)
                predictions.append(pred_value)
        
        # Inverse transform predictions
        predictions_scaled = np.array(predictions).reshape(-1, 1)
        predictions_original = self.scaler.inverse_transform(predictions_scaled).flatten()
        
        return ForecastResult(
            predictions=predictions_original,
            model_info=self.get_model_info()
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if self.model is None:
            return {}
        
        return {
            "model_type": "LSTM",
            "sequence_length": self.sequence_length,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "final_loss": self.training_losses[-1] if self.training_losses else None
        }


class AnomalyDetector:
    """
    Anomaly detection using various methods.
    """
    
    def __init__(self, method: str = "isolation_forest", **kwargs):
        """
        Initialize anomaly detector.
        
        Args:
            method: Detection method ("isolation_forest", "statistical", "kalman")
            **kwargs: Method-specific parameters
        """
        self.method = method
        self.kwargs = kwargs
        self.detector = None
        self.threshold = None
        
    def fit(self, data: Union[np.ndarray, pd.Series]) -> 'AnomalyDetector':
        """Fit anomaly detector."""
        if isinstance(data, pd.Series):
            data = data.values
        
        if self.method == "isolation_forest":
            if not SKLEARN_AVAILABLE:
                raise ImportError("sklearn is required for Isolation Forest")
            
            contamination = self.kwargs.get('contamination', 0.1)
            self.detector = IsolationForest(contamination=contamination, random_state=42)
            self.detector.fit(data.reshape(-1, 1))
            
        elif self.method == "statistical":
            # Statistical method using z-score
            self.threshold = self.kwargs.get('threshold', 3.0)
            
        elif self.method == "kalman":
            # Kalman filter based anomaly detection
            from .kalman_filter import KalmanFilter, KalmanConfig
            
            config = KalmanConfig(
                process_noise=self.kwargs.get('process_noise', 1e-5),
                measurement_noise=self.kwargs.get('measurement_noise', 1.0)
            )
            self.detector = KalmanFilter(config)
            self.detector.filter(data)
            
        logger.info(f"Fitted {self.method} anomaly detector")
        return self
    
    def detect(self, data: Union[np.ndarray, pd.Series]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies in data.
        
        Returns:
            Tuple of (anomaly_scores, anomaly_labels)
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        if self.method == "isolation_forest":
            scores = self.detector.decision_function(data.reshape(-1, 1))
            labels = self.detector.predict(data.reshape(-1, 1))
            # Convert to anomaly scores (higher = more anomalous)
            anomaly_scores = -scores
            anomaly_labels = (labels == -1).astype(int)
            
        elif self.method == "statistical":
            mean_val = np.mean(data)
            std_val = np.std(data)
            z_scores = np.abs((data - mean_val) / std_val)
            anomaly_scores = z_scores
            anomaly_labels = (z_scores > self.threshold).astype(int)
            
        elif self.method == "kalman":
            if self.detector is None:
                raise RuntimeError("Detector must be fitted first")
            
            # Use innovation sequence for anomaly detection
            innovations = np.array(self.detector.innovation_history)
            innovation_std = np.std(innovations)
            anomaly_scores = np.abs(innovations) / innovation_std
            anomaly_labels = (anomaly_scores > self.threshold).astype(int)
        
        return anomaly_scores, anomaly_labels


class TimeSeriesAnalyzer:
    """
    Comprehensive time series analysis toolkit.
    """
    
    def __init__(self):
        """Initialize the analyzer."""
        self.models = {}
        self.results = {}
        
    def add_model(self, name: str, model: BaseTimeSeriesModel) -> None:
        """Add a model to the analyzer."""
        self.models[name] = model
        
    def fit_all_models(self, data: Union[np.ndarray, pd.Series]) -> None:
        """Fit all models to the data."""
        for name, model in self.models.items():
            try:
                model.fit(data)
                logger.info(f"Successfully fitted {name} model")
            except Exception as e:
                logger.error(f"Failed to fit {name} model: {e}")
    
    def compare_forecasts(self, steps: int) -> Dict[str, ForecastResult]:
        """Compare forecasts from all models."""
        results = {}
        for name, model in self.models.items():
            try:
                result = model.predict(steps)
                results[name] = result
            except Exception as e:
                logger.error(f"Failed to forecast with {name} model: {e}")
        
        self.results = results
        return results
    
    def detect_anomalies(self, data: Union[np.ndarray, pd.Series], 
                        methods: List[str] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Detect anomalies using multiple methods."""
        if methods is None:
            methods = ["isolation_forest", "statistical", "kalman"]
        
        results = {}
        for method in methods:
            try:
                detector = AnomalyDetector(method)
                detector.fit(data)
                scores, labels = detector.detect(data)
                results[method] = (scores, labels)
            except Exception as e:
                logger.error(f"Failed to detect anomalies with {method}: {e}")
        
        return results


def create_model_factory() -> Dict[str, BaseTimeSeriesModel]:
    """
    Factory function to create common time series models.
    
    Returns:
        Dictionary of model instances
    """
    models = {}
    
    # ARIMA model
    if STATSMODELS_AVAILABLE:
        models["arima"] = ARIMAModel(auto_select=True)
    
    # Prophet model
    if PROPHET_AVAILABLE:
        models["prophet"] = ProphetModel()
    
    # LSTM model
    if TORCH_AVAILABLE:
        models["lstm"] = LSTMModel(sequence_length=10, epochs=50)
    
    return models
