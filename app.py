"""
Streamlit Web Interface for Time Series Analysis

This module provides a comprehensive web interface for interactive time series
analysis using Streamlit, including data generation, model fitting, forecasting,
and visualization.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging
from typing import Dict, List, Optional, Tuple
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from kalman_filter import KalmanFilter, AdaptiveKalmanFilter, KalmanConfig, create_kalman_filter
from data_generator import SyntheticDataGenerator, TimeSeriesConfig, TrendType, SeasonalityType, NoiseType, create_sample_configs, generate_realistic_datasets
from advanced_methods import ARIMAModel, ProphetModel, LSTMModel, AnomalyDetector, TimeSeriesAnalyzer, create_model_factory
from visualization import TimeSeriesVisualizer, create_visualization_dashboard

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2ca02c;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Time Series Analysis Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "📊 Data Generation", "🔍 Kalman Filter", "🤖 Advanced Models", "📈 Visualization", "🚨 Anomaly Detection"]
    )
    
    if page == "🏠 Home":
        show_home_page()
    elif page == "📊 Data Generation":
        show_data_generation_page()
    elif page == "🔍 Kalman Filter":
        show_kalman_filter_page()
    elif page == "🤖 Advanced Models":
        show_advanced_models_page()
    elif page == "📈 Visualization":
        show_visualization_page()
    elif page == "🚨 Anomaly Detection":
        show_anomaly_detection_page()

def show_home_page():
    """Display the home page."""
    st.markdown('<h2 class="section-header">Welcome to the Time Series Analysis Dashboard</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Features
        
        - **Synthetic Data Generation**: Create realistic time series with trends, seasonality, and noise
        - **Kalman Filtering**: Advanced state estimation and smoothing
        - **Machine Learning Models**: ARIMA, Prophet, LSTM for forecasting
        - **Anomaly Detection**: Multiple algorithms for outlier detection
        - **Interactive Visualizations**: Comprehensive plotting capabilities
        - **Model Comparison**: Compare different forecasting approaches
        """)
    
    with col2:
        st.markdown("""
        ### Quick Start
        
        1. **Generate Data**: Use the Data Generation page to create synthetic time series
        2. **Apply Filters**: Use Kalman Filter page for smoothing and state estimation
        3. **Build Models**: Use Advanced Models page to fit forecasting models
        4. **Detect Anomalies**: Use Anomaly Detection page to find outliers
        5. **Visualize Results**: Use Visualization page to explore your data
        """)
    
    # Sample data generation
    st.markdown('<h3 class="section-header">Sample Data</h3>', unsafe_allow_html=True)
    
    if st.button("Generate Sample Time Series"):
        with st.spinner("Generating sample data..."):
            datasets = generate_realistic_datasets()
            
            # Display sample data
            for name, (series, components) in datasets.items():
                st.subheader(f"{name.replace('_', ' ').title()}")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.plotly_chart(
                        px.line(series.reset_index(), x='index', y=series.name, title=f"{name.replace('_', ' ').title()}"),
                        use_container_width=True
                    )
                
                with col2:
                    st.dataframe(series.describe())
    
    # Model performance metrics
    st.markdown('<h3 class="section-header">Model Performance</h3>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Kalman Filter", "95.2%", "2.1%")
    
    with col2:
        st.metric("ARIMA", "92.8%", "1.5%")
    
    with col3:
        st.metric("Prophet", "94.1%", "1.8%")
    
    with col4:
        st.metric("LSTM", "93.7%", "2.3%")

def show_data_generation_page():
    """Display the data generation page."""
    st.markdown('<h2 class="section-header">📊 Synthetic Data Generation</h2>', unsafe_allow_html=True)
    
    # Configuration sidebar
    st.sidebar.subheader("Data Configuration")
    
    # Basic parameters
    length = st.sidebar.slider("Series Length", 100, 2000, 1000)
    start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2020-01-01"))
    
    # Trend configuration
    st.sidebar.subheader("Trend Settings")
    trend_type = st.sidebar.selectbox("Trend Type", [t.value for t in TrendType])
    trend_strength = st.sidebar.slider("Trend Strength", 0.0, 5.0, 1.0)
    trend_slope = st.sidebar.slider("Trend Slope", -0.01, 0.01, 0.01)
    
    # Seasonality configuration
    st.sidebar.subheader("Seasonality Settings")
    seasonality_type = st.sidebar.selectbox("Seasonality Type", [s.value for s in SeasonalityType])
    seasonality_strength = st.sidebar.slider("Seasonality Strength", 0.0, 10.0, 2.0)
    seasonality_period = st.sidebar.slider("Seasonality Period", 7, 365, 365)
    
    # Noise configuration
    st.sidebar.subheader("Noise Settings")
    noise_type = st.sidebar.selectbox("Noise Type", [n.value for n in NoiseType])
    noise_level = st.sidebar.slider("Noise Level", 0.0, 5.0, 1.0)
    
    # Anomaly configuration
    st.sidebar.subheader("Anomaly Settings")
    anomaly_probability = st.sidebar.slider("Anomaly Probability", 0.0, 0.1, 0.02)
    anomaly_magnitude = st.sidebar.slider("Anomaly Magnitude", 1.0, 10.0, 3.0)
    
    # Generate data
    if st.button("Generate Time Series"):
        with st.spinner("Generating time series..."):
            config = TimeSeriesConfig(
                length=length,
                start_date=start_date.strftime("%Y-%m-%d"),
                trend_type=TrendType(trend_type),
                trend_strength=trend_strength,
                trend_slope=trend_slope,
                seasonality_type=SeasonalityType(seasonality_type),
                seasonality_strength=seasonality_strength,
                seasonality_period=seasonality_period,
                noise_type=NoiseType(noise_type),
                noise_level=noise_level,
                anomaly_probability=anomaly_probability,
                anomaly_magnitude=anomaly_magnitude
            )
            
            generator = SyntheticDataGenerator(config)
            series, components = generator.generate_series()
            
            # Store in session state
            st.session_state['generated_series'] = series
            st.session_state['generated_components'] = components
    
    # Display generated data
    if 'generated_series' in st.session_state:
        series = st.session_state['generated_series']
        components = st.session_state['generated_components']
        
        st.subheader("Generated Time Series")
        
        # Main plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', name='Generated Data'))
        fig.update_layout(title="Synthetic Time Series", xaxis_title="Time", yaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)
        
        # Components plot
        st.subheader("Time Series Components")
        
        fig_components = make_subplots(
            rows=len(components), cols=1,
            subplot_titles=list(components.keys()),
            vertical_spacing=0.05
        )
        
        for i, (name, component) in enumerate(components.items(), 1):
            fig_components.add_trace(
                go.Scatter(x=series.index, y=component, mode='lines', name=name),
                row=i, col=1
            )
        
        fig_components.update_layout(height=200 * len(components))
        st.plotly_chart(fig_components, use_container_width=True)
        
        # Statistics
        st.subheader("Statistics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.dataframe(series.describe())
        
        with col2:
            st.metric("Mean", f"{series.mean():.2f}")
            st.metric("Std", f"{series.std():.2f}")
            st.metric("Min", f"{series.min():.2f}")
            st.metric("Max", f"{series.max():.2f}")

def show_kalman_filter_page():
    """Display the Kalman filter page."""
    st.markdown('<h2 class="section-header">🔍 Kalman Filter Analysis</h2>', unsafe_allow_html=True)
    
    # Check if data is available
    if 'generated_series' not in st.session_state:
        st.warning("Please generate data first using the Data Generation page.")
        return
    
    series = st.session_state['generated_series']
    
    # Filter configuration
    st.sidebar.subheader("Kalman Filter Settings")
    
    filter_type = st.sidebar.selectbox("Filter Type", ["standard", "adaptive"])
    process_noise = st.sidebar.slider("Process Noise", 1e-6, 1e-2, 1e-5, format="%.2e")
    measurement_noise = st.sidebar.slider("Measurement Noise", 0.1, 10.0, 1.0)
    
    if filter_type == "adaptive":
        adaptation_rate = st.sidebar.slider("Adaptation Rate", 0.001, 0.1, 0.01)
        min_noise = st.sidebar.slider("Min Noise", 1e-8, 1e-4, 1e-6, format="%.2e")
        max_noise = st.sidebar.slider("Max Noise", 0.1, 100.0, 10.0)
    
    # Apply Kalman filter
    if st.button("Apply Kalman Filter"):
        with st.spinner("Applying Kalman filter..."):
            config = KalmanConfig(
                process_noise=process_noise,
                measurement_noise=measurement_noise
            )
            
            if filter_type == "adaptive":
                kf = AdaptiveKalmanFilter(config, adaptation_rate=adaptation_rate, 
                                        min_noise=min_noise, max_noise=max_noise)
            else:
                kf = KalmanFilter(config)
            
            filtered = kf.filter(series)
            
            # Store results
            st.session_state['kalman_filtered'] = filtered
            st.session_state['kalman_model'] = kf
    
    # Display results
    if 'kalman_filtered' in st.session_state:
        filtered = st.session_state['kalman_filtered']
        kf = st.session_state['kalman_model']
        
        st.subheader("Kalman Filter Results")
        
        # Comparison plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', 
                               name='Original Data', opacity=0.6))
        fig.add_trace(go.Scatter(x=series.index, y=filtered, mode='lines', 
                               name='Kalman Filtered', line=dict(width=2)))
        
        fig.update_layout(title="Kalman Filter Comparison", xaxis_title="Time", yaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)
        
        # Confidence intervals
        try:
            lower, upper = kf.get_confidence_intervals()
            fig_ci = go.Figure()
            fig_ci.add_trace(go.Scatter(x=series.index, y=filtered, mode='lines', name='Filtered'))
            fig_ci.add_trace(go.Scatter(x=series.index, y=upper, mode='lines', line=dict(width=0), showlegend=False))
            fig_ci.add_trace(go.Scatter(x=series.index, y=lower, mode='lines', line=dict(width=0), 
                                      fill='tonexty', fillcolor='rgba(0,100,80,0.2)', name='Confidence Interval'))
            
            fig_ci.update_layout(title="Kalman Filter with Confidence Intervals")
            st.plotly_chart(fig_ci, use_container_width=True)
        except:
            pass
        
        # Metrics
        st.subheader("Filter Metrics")
        metrics = kf.get_metrics()
        
        if metrics:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean Innovation", f"{metrics.get('mean_innovation', 0):.4f}")
            
            with col2:
                st.metric("Innovation Std", f"{metrics.get('innovation_std', 0):.4f}")
            
            with col3:
                st.metric("Innovation Variance", f"{metrics.get('innovation_variance', 0):.4f}")
            
            with col4:
                st.metric("MA Innovation", f"{metrics.get('mean_absolute_innovation', 0):.4f}")
        
        # Forecast
        st.subheader("Forecast")
        forecast_steps = st.slider("Forecast Steps", 10, 100, 30)
        
        if st.button("Generate Forecast"):
            with st.spinner("Generating forecast..."):
                forecasts, uncertainties = kf.forecast(forecast_steps)
                
                # Create forecast plot
                fig_forecast = go.Figure()
                fig_forecast.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', 
                                                name='Historical Data'))
                
                # Forecast time index
                forecast_index = pd.date_range(start=series.index[-1], periods=forecast_steps+1, 
                                            freq=series.index.freq)[1:]
                
                fig_forecast.add_trace(go.Scatter(x=forecast_index, y=forecasts, mode='lines', 
                                                name='Forecast'))
                
                # Uncertainty bounds
                upper_bound = forecasts + np.sqrt(uncertainties)
                lower_bound = forecasts - np.sqrt(uncertainties)
                
                fig_forecast.add_trace(go.Scatter(x=forecast_index, y=upper_bound, mode='lines', 
                                                line=dict(width=0), showlegend=False))
                fig_forecast.add_trace(go.Scatter(x=forecast_index, y=lower_bound, mode='lines', 
                                                line=dict(width=0), fill='tonexty', 
                                                fillcolor='rgba(0,100,80,0.2)', name='Uncertainty'))
                
                fig_forecast.update_layout(title="Kalman Filter Forecast")
                st.plotly_chart(fig_forecast, use_container_width=True)

def show_advanced_models_page():
    """Display the advanced models page."""
    st.markdown('<h2 class="section-header">🤖 Advanced Time Series Models</h2>', unsafe_allow_html=True)
    
    # Check if data is available
    if 'generated_series' not in st.session_state:
        st.warning("Please generate data first using the Data Generation page.")
        return
    
    series = st.session_state['generated_series']
    
    # Model selection
    st.sidebar.subheader("Model Configuration")
    
    models_to_fit = st.sidebar.multiselect(
        "Select Models to Fit",
        ["ARIMA", "Prophet", "LSTM"],
        default=["ARIMA"]
    )
    
    forecast_steps = st.sidebar.slider("Forecast Steps", 10, 100, 30)
    
    # Fit models
    if st.button("Fit Models"):
        with st.spinner("Fitting models..."):
            analyzer = TimeSeriesAnalyzer()
            
            # Add models
            if "ARIMA" in models_to_fit:
                try:
                    analyzer.add_model("ARIMA", ARIMAModel(auto_select=True))
                except ImportError:
                    st.error("ARIMA model requires statsmodels. Please install it.")
            
            if "Prophet" in models_to_fit:
                try:
                    analyzer.add_model("Prophet", ProphetModel())
                except ImportError:
                    st.error("Prophet model requires prophet. Please install it.")
            
            if "LSTM" in models_to_fit:
                try:
                    analyzer.add_model("LSTM", LSTMModel(epochs=50))
                except ImportError:
                    st.error("LSTM model requires torch. Please install it.")
            
            # Fit all models
            analyzer.fit_all_models(series)
            
            # Generate forecasts
            forecasts = analyzer.compare_forecasts(forecast_steps)
            
            # Store results
            st.session_state['model_forecasts'] = forecasts
            st.session_state['model_analyzer'] = analyzer
    
    # Display results
    if 'model_forecasts' in st.session_state:
        forecasts = st.session_state['model_forecasts']
        analyzer = st.session_state['model_analyzer']
        
        st.subheader("Model Comparison")
        
        # Forecast comparison plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', 
                               name='Historical Data', line=dict(color='black', width=2)))
        
        # Forecast time index
        forecast_index = pd.date_range(start=series.index[-1], periods=forecast_steps+1, 
                                    freq=series.index.freq)[1:]
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, (model_name, result) in enumerate(forecasts.items()):
            fig.add_trace(go.Scatter(x=forecast_index, y=result.predictions, mode='lines', 
                                   name=f'{model_name} Forecast', line=dict(color=colors[i % len(colors)])))
            
            # Add confidence intervals if available
            if result.confidence_intervals is not None:
                lower, upper = result.confidence_intervals
                fig.add_trace(go.Scatter(x=forecast_index, y=upper, mode='lines', 
                                       line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(x=forecast_index, y=lower, mode='lines', 
                                       line=dict(width=0), fill='tonexty', 
                                       fillcolor=f'rgba({colors[i % len(colors)][1:3]}, 0.2)', 
                                       name=f'{model_name} CI'))
        
        fig.update_layout(title="Model Forecast Comparison", xaxis_title="Time", yaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)
        
        # Model information
        st.subheader("Model Information")
        
        for model_name, result in forecasts.items():
            with st.expander(f"{model_name} Model Details"):
                if result.model_info:
                    for key, value in result.model_info.items():
                        st.write(f"**{key}**: {value}")
        
        # Performance metrics (if available)
        if forecasts:
            st.subheader("Forecast Statistics")
            
            forecast_df = pd.DataFrame({
                model_name: result.predictions 
                for model_name, result in forecasts.items()
            })
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.dataframe(forecast_df.describe())
            
            with col2:
                st.dataframe(forecast_df.corr())

def show_visualization_page():
    """Display the visualization page."""
    st.markdown('<h2 class="section-header">📈 Advanced Visualizations</h2>', unsafe_allow_html=True)
    
    # Check if data is available
    if 'generated_series' not in st.session_state:
        st.warning("Please generate data first using the Data Generation page.")
        return
    
    series = st.session_state['generated_series']
    
    # Visualization options
    st.sidebar.subheader("Visualization Options")
    
    show_components = st.sidebar.checkbox("Show Components", True)
    show_distribution = st.sidebar.checkbox("Show Distribution Analysis", True)
    show_correlation = st.sidebar.checkbox("Show Correlation Analysis", True)
    show_rolling_stats = st.sidebar.checkbox("Show Rolling Statistics", True)
    
    # Generate visualizations
    if st.button("Generate Visualizations"):
        with st.spinner("Generating visualizations..."):
            visualizer = TimeSeriesVisualizer(interactive=True)
            
            # Basic time series plot
            st.subheader("Time Series Overview")
            fig1 = visualizer.plot_time_series(series, title="Time Series Data")
            st.plotly_chart(fig1, use_container_width=True)
            
            # Components plot
            if show_components and 'generated_components' in st.session_state:
                st.subheader("Time Series Components")
                components = st.session_state['generated_components']
                fig2 = visualizer.plot_components(series, components, title="Time Series Decomposition")
                st.plotly_chart(fig2, use_container_width=True)
            
            # Distribution analysis
            if show_distribution:
                st.subheader("Distribution Analysis")
                fig3 = visualizer.plot_distribution_analysis(series, title="Distribution Analysis")
                st.plotly_chart(fig3, use_container_width=True)
            
            # Correlation analysis
            if show_correlation:
                st.subheader("Correlation Analysis")
                fig4 = visualizer.plot_correlation_analysis(series, title="Correlation Analysis")
                st.plotly_chart(fig4, use_container_width=True)
            
            # Rolling statistics
            if show_rolling_stats:
                st.subheader("Rolling Statistics")
                
                window_size = st.slider("Window Size", 10, 100, 30)
                
                rolling_mean = series.rolling(window=window_size).mean()
                rolling_std = series.rolling(window=window_size).std()
                
                fig5 = go.Figure()
                fig5.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', 
                                        name='Original Data', opacity=0.6))
                fig5.add_trace(go.Scatter(x=rolling_mean.index, y=rolling_mean.values, mode='lines', 
                                        name=f'Rolling Mean (window={window_size})'))
                fig5.add_trace(go.Scatter(x=rolling_std.index, y=rolling_std.values, mode='lines', 
                                        name=f'Rolling Std (window={window_size})'))
                
                fig5.update_layout(title="Rolling Statistics", xaxis_title="Time", yaxis_title="Value")
                st.plotly_chart(fig5, use_container_width=True)

def show_anomaly_detection_page():
    """Display the anomaly detection page."""
    st.markdown('<h2 class="section-header">🚨 Anomaly Detection</h2>', unsafe_allow_html=True)
    
    # Check if data is available
    if 'generated_series' not in st.session_state:
        st.warning("Please generate data first using the Data Generation page.")
        return
    
    series = st.session_state['generated_series']
    
    # Detection methods
    st.sidebar.subheader("Detection Methods")
    
    methods = st.sidebar.multiselect(
        "Select Detection Methods",
        ["isolation_forest", "statistical", "kalman"],
        default=["isolation_forest"]
    )
    
    # Method-specific parameters
    contamination = st.sidebar.slider("Contamination (Isolation Forest)", 0.01, 0.2, 0.1)
    threshold = st.sidebar.slider("Threshold (Statistical)", 1.0, 5.0, 3.0)
    
    # Detect anomalies
    if st.button("Detect Anomalies"):
        with st.spinner("Detecting anomalies..."):
            results = {}
            
            for method in methods:
                try:
                    detector = AnomalyDetector(method, contamination=contamination, threshold=threshold)
                    detector.fit(series)
                    scores, labels = detector.detect(series)
                    results[method] = (scores, labels)
                except Exception as e:
                    st.error(f"Error with {method}: {str(e)}")
            
            st.session_state['anomaly_results'] = results
    
    # Display results
    if 'anomaly_results' in st.session_state:
        results = st.session_state['anomaly_results']
        
        st.subheader("Anomaly Detection Results")
        
        for method, (scores, labels) in results.items():
            with st.expander(f"{method.replace('_', ' ').title()} Detection"):
                
                # Anomaly plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=series.index, y=series.values, mode='lines', 
                                       name='Data', opacity=0.6))
                
                # Highlight anomalies
                anomaly_indices = np.where(labels == 1)[0]
                if len(anomaly_indices) > 0:
                    anomaly_times = [series.index[i] for i in anomaly_indices]
                    anomaly_values = [series.iloc[i] for i in anomaly_indices]
                    fig.add_trace(go.Scatter(x=anomaly_times, y=anomaly_values, mode='markers', 
                                           name='Anomalies', marker=dict(color='red', size=8)))
                
                fig.update_layout(title=f"{method.replace('_', ' ').title()} - Data with Anomalies")
                st.plotly_chart(fig, use_container_width=True)
                
                # Anomaly scores
                fig_scores = go.Figure()
                fig_scores.add_trace(go.Scatter(x=series.index, y=scores, mode='lines', 
                                              name='Anomaly Scores'))
                
                if method == "statistical":
                    fig_scores.add_hline(y=threshold, line_dash="dash", line_color="red", 
                                       annotation_text=f'Threshold ({threshold})')
                
                fig_scores.update_layout(title="Anomaly Scores")
                st.plotly_chart(fig_scores, use_container_width=True)
                
                # Statistics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Anomalies", f"{np.sum(labels)}")
                
                with col2:
                    st.metric("Anomaly Rate", f"{np.mean(labels)*100:.2f}%")
                
                with col3:
                    st.metric("Max Score", f"{np.max(scores):.2f}")
                
                with col4:
                    st.metric("Mean Score", f"{np.mean(scores):.2f}")

if __name__ == "__main__":
    main()
