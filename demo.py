#!/usr/bin/env python3
"""
Time Series Analysis Demo Script

This script demonstrates the key features of the time series analysis project
including data generation, Kalman filtering, advanced models, and visualization.
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from kalman_filter import KalmanFilter, AdaptiveKalmanFilter, KalmanConfig
from data_generator import SyntheticDataGenerator, TimeSeriesConfig, TrendType, SeasonalityType, NoiseType
from advanced_methods import ARIMAModel, AnomalyDetector, TimeSeriesAnalyzer
from visualization import TimeSeriesVisualizer
from config import setup_logging

def main():
    """Main demo function."""
    print("=" * 60)
    print("TIME SERIES ANALYSIS DEMO")
    print("=" * 60)
    
    # Setup logging
    config_manager, logger_setup, performance_monitor = setup_logging()
    logger = logger_setup.get_logger(__name__)
    
    # 1. Generate synthetic data
    print("\n1. Generating synthetic time series data...")
    data_config = TimeSeriesConfig(
        length=500,
        trend_type=TrendType.EXPONENTIAL,
        trend_strength=1.0,
        trend_slope=0.001,
        seasonality_type=SeasonalityType.SINE,
        seasonality_strength=2.0,
        seasonality_period=100,
        noise_type=NoiseType.GAUSSIAN,
        noise_level=1.0,
        anomaly_probability=0.02,
        random_seed=42
    )
    
    generator = SyntheticDataGenerator(data_config)
    series, components = generator.generate_series()
    
    print(f"   Generated {len(series)} data points")
    print(f"   Date range: {series.index[0]} to {series.index[-1]}")
    print(f"   Components: {list(components.keys())}")
    
    # 2. Apply Kalman filter
    print("\n2. Applying Kalman filter...")
    kalman_config = KalmanConfig(
        process_noise=1e-5,
        measurement_noise=1.0
    )
    
    kf = KalmanFilter(kalman_config)
    filtered = kf.filter(series)
    
    # Generate forecast
    forecasts, uncertainties = kf.forecast(30)
    
    print(f"   Filtered {len(filtered)} data points")
    print(f"   Generated {len(forecasts)} forecast points")
    
    # Get metrics
    metrics = kf.get_metrics()
    print(f"   Mean innovation: {metrics.get('mean_innovation', 0):.4f}")
    print(f"   Innovation std: {metrics.get('innovation_std', 0):.4f}")
    
    # 3. Apply adaptive Kalman filter
    print("\n3. Applying adaptive Kalman filter...")
    adaptive_kf = AdaptiveKalmanFilter(
        kalman_config,
        adaptation_rate=0.01,
        min_noise=1e-6,
        max_noise=10.0
    )
    adaptive_filtered = adaptive_kf.filter(series)
    
    print(f"   Adaptive filtering completed")
    
    # 4. Try advanced models
    print("\n4. Testing advanced models...")
    analyzer = TimeSeriesAnalyzer()
    
    # Add ARIMA model if available
    try:
        analyzer.add_model("ARIMA", ARIMAModel(auto_select=True))
        print("   Added ARIMA model")
    except ImportError:
        print("   ARIMA model not available (statsmodels required)")
    
    # Fit models if any were added
    if analyzer.models:
        analyzer.fit_all_models(series)
        model_forecasts = analyzer.compare_forecasts(30)
        print(f"   Generated forecasts from {len(model_forecasts)} models")
    else:
        print("   No advanced models available")
        model_forecasts = {}
    
    # 5. Anomaly detection
    print("\n5. Detecting anomalies...")
    try:
        detector = AnomalyDetector("statistical", threshold=2.5)
        detector.fit(series)
        scores, labels = detector.detect(series)
        n_anomalies = sum(labels)
        print(f"   Detected {n_anomalies} anomalies ({n_anomalies/len(series)*100:.2f}%)")
    except ImportError:
        print("   Anomaly detection not available (sklearn required)")
        scores, labels = None, None
    
    # 6. Create visualizations
    print("\n6. Creating visualizations...")
    visualizer = TimeSeriesVisualizer(interactive=False)
    
    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    # Plot 1: Time series with Kalman filter
    fig1 = visualizer.plot_kalman_filter_results(
        series.values, filtered,
        title="Kalman Filter Results"
    )
    fig1.savefig(output_dir / "kalman_filter_results.png", dpi=300, bbox_inches='tight')
    plt.close(fig1)
    
    # Plot 2: Components
    fig2 = visualizer.plot_components(series, components, title="Time Series Components")
    fig2.savefig(output_dir / "time_series_components.png", dpi=300, bbox_inches='tight')
    plt.close(fig2)
    
    # Plot 3: Forecast comparison
    if model_forecasts:
        fig3 = visualizer.plot_model_comparison(series, {
            name: result.predictions for name, result in model_forecasts.items()
        }, title="Model Forecast Comparison")
        fig3.savefig(output_dir / "model_comparison.png", dpi=300, bbox_inches='tight')
        plt.close(fig3)
    
    # Plot 4: Anomaly detection
    if scores is not None and labels is not None:
        fig4 = visualizer.plot_anomalies(series, scores, labels, title="Anomaly Detection")
        fig4.savefig(output_dir / "anomaly_detection.png", dpi=300, bbox_inches='tight')
        plt.close(fig4)
    
    print(f"   Saved visualizations to {output_dir}/")
    
    # 7. Summary
    print("\n" + "=" * 60)
    print("DEMO SUMMARY")
    print("=" * 60)
    print(f"Dataset: {len(series)} data points")
    print(f"Kalman filtering: ✓")
    print(f"Adaptive filtering: ✓")
    print(f"Advanced models: {len(model_forecasts)}")
    print(f"Anomaly detection: {'✓' if scores is not None else '✗'}")
    print(f"Visualizations: ✓")
    
    # Performance metrics
    performance_metrics = performance_monitor.get_metrics()
    if performance_metrics:
        print(f"\nPerformance:")
        for operation, duration in performance_metrics.items():
            if 'duration' in operation:
                print(f"  {operation.replace('_duration', '')}: {duration:.4f}s")
    
    print(f"\nDemo completed successfully!")
    print(f"Check the 'output' directory for generated plots.")
    
    # Save results
    results_dir = Path("data/processed")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save data
    series.to_csv(results_dir / "demo_series.csv")
    pd.DataFrame(components).to_csv(results_dir / "demo_components.csv")
    
    # Save Kalman results
    kalman_results = pd.DataFrame({
        'original': series.values,
        'filtered': filtered,
        'adaptive_filtered': adaptive_filtered
    }, index=series.index)
    kalman_results.to_csv(results_dir / "demo_kalman_results.csv")
    
    print(f"Results saved to {results_dir}/")

if __name__ == "__main__":
    main()
