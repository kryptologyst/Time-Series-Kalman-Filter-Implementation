"""
Unit Tests for Time Series Analysis Project

This module contains comprehensive unit tests for all components of the
time series analysis project including Kalman filters, data generation,
advanced methods, and visualization.
"""

import unittest
import numpy as np
import pandas as pd
import tempfile
import os
import sys
from unittest.mock import patch, MagicMock
from pathlib import Path

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from kalman_filter import KalmanFilter, AdaptiveKalmanFilter, KalmanConfig, create_kalman_filter
from data_generator import SyntheticDataGenerator, TimeSeriesConfig, TrendType, SeasonalityType, NoiseType
from advanced_methods import ARIMAModel, ProphetModel, LSTMModel, AnomalyDetector, TimeSeriesAnalyzer
from visualization import TimeSeriesVisualizer
from config import ConfigManager, LoggerSetup, PerformanceMonitor, AppConfig


class TestKalmanFilter(unittest.TestCase):
    """Test cases for Kalman Filter implementation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = KalmanConfig()
        self.kf = KalmanFilter(self.config)
        
        # Generate test data
        np.random.seed(42)
        self.test_data = np.random.normal(0, 1, 100)
        self.true_values = np.linspace(0, 10, 100)
        self.observations = self.true_values + np.random.normal(0, 0.5, 100)
    
    def test_kalman_filter_initialization(self):
        """Test Kalman filter initialization."""
        self.assertIsInstance(self.kf, KalmanFilter)
        self.assertEqual(self.kf.config.process_noise, self.config.process_noise)
        self.assertEqual(self.kf.config.measurement_noise, self.config.measurement_noise)
        self.assertFalse(self.kf._initialized)
    
    def test_kalman_filter_reset(self):
        """Test Kalman filter reset functionality."""
        self.kf.reset()
        self.assertEqual(len(self.kf.state_history), 0)
        self.assertEqual(len(self.kf.covariance_history), 0)
        self.assertFalse(self.kf._initialized)
    
    def test_kalman_filter_update(self):
        """Test Kalman filter update step."""
        # Test initialization with first observation
        state, cov, innovation, gain = self.kf.update(self.observations[0])
        
        self.assertEqual(len(self.kf.state_history), 1)
        self.assertEqual(len(self.kf.covariance_history), 1)
        self.assertTrue(self.kf._initialized)
        self.assertEqual(innovation, 0.0)  # First observation has no innovation
        
        # Test subsequent updates
        state, cov, innovation, gain = self.kf.update(self.observations[1])
        
        self.assertEqual(len(self.kf.state_history), 2)
        self.assertNotEqual(innovation, 0.0)  # Should have innovation now
    
    def test_kalman_filter_filter(self):
        """Test Kalman filter on full dataset."""
        filtered = self.kf.filter(self.observations)
        
        self.assertEqual(len(filtered), len(self.observations))
        self.assertTrue(np.all(np.isfinite(filtered)))
        
        # Check that filtered values are reasonable
        self.assertGreater(np.std(filtered), 0)  # Should have some variation
    
    def test_kalman_filter_forecast(self):
        """Test Kalman filter forecasting."""
        # First fit the filter
        self.kf.filter(self.observations)
        
        # Test forecasting
        forecasts, uncertainties = self.kf.forecast(10)
        
        self.assertEqual(len(forecasts), 10)
        self.assertEqual(len(uncertainties), 10)
        self.assertTrue(np.all(np.isfinite(forecasts)))
        self.assertTrue(np.all(uncertainties > 0))  # Uncertainties should be positive
    
    def test_kalman_filter_confidence_intervals(self):
        """Test confidence interval calculation."""
        self.kf.filter(self.observations)
        
        lower, upper = self.kf.get_confidence_intervals()
        
        self.assertEqual(len(lower), len(self.observations))
        self.assertEqual(len(upper), len(self.observations))
        self.assertTrue(np.all(upper >= lower))  # Upper bounds should be >= lower bounds
    
    def test_kalman_filter_metrics(self):
        """Test performance metrics calculation."""
        self.kf.filter(self.observations)
        
        metrics = self.kf.get_metrics()
        
        self.assertIsInstance(metrics, dict)
        self.assertIn('mean_innovation', metrics)
        self.assertIn('innovation_std', metrics)
        self.assertIn('innovation_variance', metrics)
    
    def test_adaptive_kalman_filter(self):
        """Test adaptive Kalman filter."""
        adaptive_kf = AdaptiveKalmanFilter(self.config)
        
        # Test that it inherits from KalmanFilter
        self.assertIsInstance(adaptive_kf, KalmanFilter)
        
        # Test adaptation
        filtered = adaptive_kf.filter(self.observations)
        
        self.assertEqual(len(filtered), len(self.observations))
        self.assertTrue(adaptive_kf._initialized)
    
    def test_create_kalman_filter_factory(self):
        """Test Kalman filter factory function."""
        # Test standard filter
        kf = create_kalman_filter("standard")
        self.assertIsInstance(kf, KalmanFilter)
        
        # Test adaptive filter
        adaptive_kf = create_kalman_filter("adaptive")
        self.assertIsInstance(adaptive_kf, AdaptiveKalmanFilter)


class TestSyntheticDataGenerator(unittest.TestCase):
    """Test cases for synthetic data generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = TimeSeriesConfig(length=100, random_seed=42)
        self.generator = SyntheticDataGenerator(self.config)
    
    def test_generator_initialization(self):
        """Test data generator initialization."""
        self.assertIsInstance(self.generator, SyntheticDataGenerator)
        self.assertEqual(self.generator.config.length, 100)
        self.assertEqual(self.generator.config.random_seed, 42)
    
    def test_time_index_generation(self):
        """Test time index generation."""
        time_index = self.generator.generate_time_index()
        
        self.assertIsInstance(time_index, pd.DatetimeIndex)
        self.assertEqual(len(time_index), 100)
    
    def test_trend_generation(self):
        """Test trend component generation."""
        time_index = self.generator.generate_time_index()
        trend = self.generator.generate_trend(time_index)
        
        self.assertEqual(len(trend), 100)
        self.assertTrue(np.all(np.isfinite(trend)))
    
    def test_seasonality_generation(self):
        """Test seasonality component generation."""
        time_index = self.generator.generate_time_index()
        seasonality = self.generator.generate_seasonality(time_index)
        
        self.assertEqual(len(seasonality), 100)
        self.assertTrue(np.all(np.isfinite(seasonality)))
    
    def test_noise_generation(self):
        """Test noise component generation."""
        noise = self.generator.generate_noise(100)
        
        self.assertEqual(len(noise), 100)
        self.assertTrue(np.all(np.isfinite(noise)))
    
    def test_anomaly_generation(self):
        """Test anomaly generation."""
        anomalies = self.generator.generate_anomalies(100)
        
        self.assertEqual(len(anomalies), 100)
        self.assertTrue(np.all(np.isfinite(anomalies)))
    
    def test_series_generation(self):
        """Test complete series generation."""
        series, components = self.generator.generate_series()
        
        self.assertIsInstance(series, pd.Series)
        self.assertEqual(len(series), 100)
        self.assertIsInstance(components, dict)
        
        # Check that all components have the same length
        for component in components.values():
            self.assertEqual(len(component), 100)
    
    def test_multiple_series_generation(self):
        """Test multiple series generation."""
        configs = [TimeSeriesConfig(length=50, random_seed=i) for i in range(3)]
        series_dict = self.generator.generate_multiple_series(3, configs)
        
        self.assertEqual(len(series_dict), 3)
        for name, series in series_dict.items():
            self.assertIsInstance(series, pd.Series)
            self.assertEqual(len(series), 50)


class TestAdvancedMethods(unittest.TestCase):
    """Test cases for advanced time series methods."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.test_data = pd.Series(
            np.random.normal(0, 1, 100),
            index=pd.date_range('2020-01-01', periods=100, freq='D')
        )
    
    def test_arima_model(self):
        """Test ARIMA model implementation."""
        try:
            arima = ARIMAModel(auto_select=True)
            arima.fit(self.test_data)
            
            # Test prediction
            result = arima.predict(10)
            
            self.assertEqual(len(result.predictions), 10)
            self.assertIsNotNone(result.model_info)
            
        except ImportError:
            self.skipTest("statsmodels not available")
    
    def test_prophet_model(self):
        """Test Prophet model implementation."""
        try:
            prophet = ProphetModel()
            prophet.fit(self.test_data)
            
            # Test prediction
            result = prophet.predict(10)
            
            self.assertEqual(len(result.predictions), 10)
            self.assertIsNotNone(result.model_info)
            
        except ImportError:
            self.skipTest("prophet not available")
    
    def test_lstm_model(self):
        """Test LSTM model implementation."""
        try:
            lstm = LSTMModel(epochs=5)  # Reduced epochs for testing
            lstm.fit(self.test_data)
            
            # Test prediction
            result = lstm.predict(10)
            
            self.assertEqual(len(result.predictions), 10)
            self.assertIsNotNone(result.model_info)
            
        except ImportError:
            self.skipTest("torch not available")
    
    def test_anomaly_detector(self):
        """Test anomaly detection."""
        try:
            detector = AnomalyDetector("statistical", threshold=2.0)
            detector.fit(self.test_data)
            
            scores, labels = detector.detect(self.test_data)
            
            self.assertEqual(len(scores), len(self.test_data))
            self.assertEqual(len(labels), len(self.test_data))
            self.assertTrue(np.all(np.isin(labels, [0, 1])))  # Binary labels
            
        except ImportError:
            self.skipTest("sklearn not available")
    
    def test_time_series_analyzer(self):
        """Test time series analyzer."""
        analyzer = TimeSeriesAnalyzer()
        
        # Add a simple model (mock)
        mock_model = MagicMock()
        mock_model.fit.return_value = mock_model
        mock_model.predict.return_value = MagicMock(predictions=np.random.normal(0, 1, 10))
        
        analyzer.add_model("test_model", mock_model)
        
        # Test fitting
        analyzer.fit_all_models(self.test_data)
        
        # Test forecasting
        forecasts = analyzer.compare_forecasts(10)
        
        self.assertIn("test_model", forecasts)


class TestVisualization(unittest.TestCase):
    """Test cases for visualization module."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.visualizer = TimeSeriesVisualizer()
        
        # Generate test data
        np.random.seed(42)
        self.test_data = pd.Series(
            np.random.normal(0, 1, 100),
            index=pd.date_range('2020-01-01', periods=100, freq='D')
        )
        
        self.components = {
            'trend': np.linspace(0, 10, 100),
            'seasonality': np.sin(np.linspace(0, 4*np.pi, 100)),
            'noise': np.random.normal(0, 0.5, 100)
        }
    
    def test_visualizer_initialization(self):
        """Test visualizer initialization."""
        self.assertIsInstance(self.visualizer, TimeSeriesVisualizer)
        self.assertIsInstance(self.visualizer.colors, list)
        self.assertGreater(len(self.visualizer.colors), 0)
    
    def test_plot_time_series(self):
        """Test time series plotting."""
        fig = self.visualizer.plot_time_series(self.test_data, title="Test Plot")
        
        self.assertIsNotNone(fig)
        # Check that the figure has the expected number of axes
        self.assertEqual(len(fig.axes), 1)
    
    def test_plot_components(self):
        """Test components plotting."""
        fig = self.visualizer.plot_components(self.test_data, self.components)
        
        self.assertIsNotNone(fig)
        # Should have 4 subplots (original + 3 components)
        self.assertEqual(len(fig.axes), 4)
    
    def test_plot_forecast(self):
        """Test forecast plotting."""
        forecast = np.random.normal(0, 1, 20)
        fig = self.visualizer.plot_forecast(self.test_data, forecast)
        
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 1)
    
    def test_plot_model_comparison(self):
        """Test model comparison plotting."""
        forecasts = {
            'Model1': np.random.normal(0, 1, 20),
            'Model2': np.random.normal(0, 1, 20)
        }
        fig = self.visualizer.plot_model_comparison(self.test_data, forecasts)
        
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 1)
    
    def test_plot_anomalies(self):
        """Test anomaly plotting."""
        anomaly_scores = np.random.exponential(1, 100)
        anomaly_labels = (anomaly_scores > 2).astype(int)
        
        fig = self.visualizer.plot_anomalies(self.test_data, anomaly_scores, anomaly_labels)
        
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 2)  # Should have 2 subplots
    
    def test_plot_kalman_filter_results(self):
        """Test Kalman filter results plotting."""
        observations = self.test_data.values
        filtered = observations + np.random.normal(0, 0.1, len(observations))
        
        fig = self.visualizer.plot_kalman_filter_results(observations, filtered)
        
        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 1)


class TestConfig(unittest.TestCase):
    """Test cases for configuration management."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.temp_dir, "test_config.yaml")
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_config_manager_initialization(self):
        """Test configuration manager initialization."""
        config_manager = ConfigManager(self.config_path)
        
        self.assertIsInstance(config_manager, ConfigManager)
        self.assertIsNotNone(config_manager.config)
    
    def test_config_save_load(self):
        """Test configuration save and load."""
        config_manager = ConfigManager(self.config_path)
        
        # Modify configuration
        config_manager.config.project_name = "Test Project"
        config_manager.config.version = "2.0.0"
        
        # Save configuration
        config_manager.save_config()
        
        # Load configuration
        new_config_manager = ConfigManager(self.config_path)
        
        self.assertEqual(new_config_manager.config.project_name, "Test Project")
        self.assertEqual(new_config_manager.config.version, "2.0.0")
    
    def test_logger_setup(self):
        """Test logger setup."""
        from config import LoggingConfig
        
        logging_config = LoggingConfig(level="DEBUG")
        logger_setup = LoggerSetup(logging_config)
        
        self.assertIsInstance(logger_setup, LoggerSetup)
        
        # Test getting logger
        logger = logger_setup.get_logger("test_logger")
        self.assertIsInstance(logger, logging.Logger)
    
    def test_performance_monitor(self):
        """Test performance monitoring."""
        logger = logging.getLogger("test")
        monitor = PerformanceMonitor(logger)
        
        # Test timing
        monitor.start_timer("test_operation")
        import time
        time.sleep(0.01)  # Small delay
        duration = monitor.end_timer("test_operation")
        
        self.assertGreater(duration, 0)
        
        # Test metrics
        monitor.log_metric("test_metric", 42.0)
        metrics = monitor.get_metrics()
        
        self.assertIn("test_metric", metrics)
        self.assertEqual(metrics["test_metric"], 42.0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        
        # Generate test data
        self.generator = SyntheticDataGenerator(TimeSeriesConfig(length=200, random_seed=42))
        self.series, self.components = self.generator.generate_series()
    
    def test_end_to_end_kalman_filtering(self):
        """Test complete Kalman filtering pipeline."""
        # Apply Kalman filter
        kf = KalmanFilter()
        filtered = kf.filter(self.series)
        
        # Test forecasting
        forecasts, uncertainties = kf.forecast(20)
        
        # Test confidence intervals
        lower, upper = kf.get_confidence_intervals()
        
        # Test metrics
        metrics = kf.get_metrics()
        
        # Verify results
        self.assertEqual(len(filtered), len(self.series))
        self.assertEqual(len(forecasts), 20)
        self.assertEqual(len(uncertainties), 20)
        self.assertEqual(len(lower), len(self.series))
        self.assertEqual(len(upper), len(self.series))
        self.assertIsInstance(metrics, dict)
    
    def test_end_to_end_anomaly_detection(self):
        """Test complete anomaly detection pipeline."""
        try:
            # Detect anomalies
            detector = AnomalyDetector("statistical", threshold=2.0)
            detector.fit(self.series)
            scores, labels = detector.detect(self.series)
            
            # Verify results
            self.assertEqual(len(scores), len(self.series))
            self.assertEqual(len(labels), len(self.series))
            self.assertTrue(np.all(np.isin(labels, [0, 1])))
            
        except ImportError:
            self.skipTest("sklearn not available")
    
    def test_end_to_end_visualization(self):
        """Test complete visualization pipeline."""
        visualizer = TimeSeriesVisualizer()
        
        # Test various plots
        fig1 = visualizer.plot_time_series(self.series)
        fig2 = visualizer.plot_components(self.series, self.components)
        
        # Test with forecast
        forecast = np.random.normal(0, 1, 20)
        fig3 = visualizer.plot_forecast(self.series, forecast)
        
        # Verify results
        self.assertIsNotNone(fig1)
        self.assertIsNotNone(fig2)
        self.assertIsNotNone(fig3)


def run_tests():
    """Run all tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestKalmanFilter,
        TestSyntheticDataGenerator,
        TestAdvancedMethods,
        TestVisualization,
        TestConfig,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
