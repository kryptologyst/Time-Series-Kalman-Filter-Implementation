"""
Comprehensive Time Series Visualization Module

This module provides extensive visualization capabilities for time series analysis,
including plots for trends, seasonality, anomalies, forecasts, and model comparisons.
"""

from typing import Optional, Tuple, List, Dict, Any, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure
import seaborn as sns
from datetime import datetime, timedelta
import logging

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logging.warning("plotly not available. Interactive plots will be disabled.")

logger = logging.getLogger(__name__)


class TimeSeriesVisualizer:
    """
    Comprehensive time series visualization toolkit.
    
    This class provides methods for creating various types of plots
    for time series analysis and forecasting.
    """
    
    def __init__(self, style: str = "seaborn-v0_8", figsize: Tuple[int, int] = (12, 8),
                 interactive: bool = False):
        """
        Initialize the visualizer.
        
        Args:
            style: Matplotlib style to use
            figsize: Default figure size
            interactive: Whether to use plotly for interactive plots
        """
        self.style = style
        self.figsize = figsize
        self.interactive = interactive and PLOTLY_AVAILABLE
        
        # Set matplotlib style
        plt.style.use(style)
        
        # Set default parameters
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        
        logger.info(f"Initialized visualizer with style: {style}, interactive: {self.interactive}")
    
    def plot_time_series(self, data: Union[np.ndarray, pd.Series], 
                        title: str = "Time Series", 
                        xlabel: str = "Time", 
                        ylabel: str = "Value",
                        show_grid: bool = True,
                        **kwargs) -> Figure:
        """
        Plot a basic time series.
        
        Args:
            data: Time series data
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            show_grid: Whether to show grid
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_time_series_interactive(data, title, xlabel, ylabel, **kwargs)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if isinstance(data, pd.Series):
            ax.plot(data.index, data.values, **kwargs)
        else:
            ax.plot(data, **kwargs)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        
        if show_grid:
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_components(self, data: Union[np.ndarray, pd.Series], 
                       components: Dict[str, np.ndarray],
                       title: str = "Time Series Components",
                       **kwargs) -> Figure:
        """
        Plot time series components (trend, seasonality, noise).
        
        Args:
            data: Original time series
            components: Dictionary of component arrays
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_components_interactive(data, components, title, **kwargs)
        
        n_components = len(components) + 1  # +1 for original data
        fig, axes = plt.subplots(n_components, 1, figsize=(self.figsize[0], self.figsize[1] * n_components / 3))
        
        if n_components == 1:
            axes = [axes]
        
        # Plot original data
        if isinstance(data, pd.Series):
            axes[0].plot(data.index, data.values, color=self.colors[0], linewidth=2)
            time_index = data.index
        else:
            axes[0].plot(data, color=self.colors[0], linewidth=2)
            time_index = range(len(data))
        
        axes[0].set_title("Original Data", fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Plot components
        for i, (name, component) in enumerate(components.items(), 1):
            axes[i].plot(time_index, component, color=self.colors[i % len(self.colors)], linewidth=2)
            axes[i].set_title(f"{name.title()} Component", fontweight='bold')
            axes[i].grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_forecast(self, data: Union[np.ndarray, pd.Series],
                     forecast: np.ndarray,
                     confidence_intervals: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                     forecast_start: Optional[int] = None,
                     title: str = "Time Series Forecast",
                     **kwargs) -> Figure:
        """
        Plot time series with forecast.
        
        Args:
            data: Historical data
            forecast: Forecast values
            confidence_intervals: Tuple of (lower, upper) confidence bounds
            forecast_start: Index where forecast starts
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_forecast_interactive(data, forecast, confidence_intervals, 
                                                forecast_start, title, **kwargs)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if isinstance(data, pd.Series):
            time_index = data.index
            ax.plot(time_index, data.values, label='Historical Data', color=self.colors[0], linewidth=2)
        else:
            time_index = range(len(data))
            ax.plot(time_index, data, label='Historical Data', color=self.colors[0], linewidth=2)
        
        # Determine forecast start
        if forecast_start is None:
            forecast_start = len(data)
        
        # Create forecast time index
        if isinstance(data, pd.Series):
            forecast_index = pd.date_range(start=data.index[-1], periods=len(forecast)+1, freq=data.index.freq)[1:]
        else:
            forecast_index = range(forecast_start, forecast_start + len(forecast))
        
        # Plot forecast
        ax.plot(forecast_index, forecast, label='Forecast', color=self.colors[1], linewidth=2)
        
        # Plot confidence intervals
        if confidence_intervals is not None:
            lower, upper = confidence_intervals
            ax.fill_between(forecast_index, lower, upper, alpha=0.3, 
                           color=self.colors[1], label='Confidence Interval')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, data: Union[np.ndarray, pd.Series],
                            forecasts: Dict[str, np.ndarray],
                            forecast_start: Optional[int] = None,
                            title: str = "Model Comparison",
                            **kwargs) -> Figure:
        """
        Compare forecasts from multiple models.
        
        Args:
            data: Historical data
            forecasts: Dictionary mapping model names to forecast arrays
            forecast_start: Index where forecast starts
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_model_comparison_interactive(data, forecasts, forecast_start, title, **kwargs)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if isinstance(data, pd.Series):
            time_index = data.index
            ax.plot(time_index, data.values, label='Historical Data', color='black', linewidth=2)
        else:
            time_index = range(len(data))
            ax.plot(time_index, data, label='Historical Data', color='black', linewidth=2)
        
        # Determine forecast start
        if forecast_start is None:
            forecast_start = len(data)
        
        # Create forecast time index
        if isinstance(data, pd.Series):
            forecast_index = pd.date_range(start=data.index[-1], periods=len(list(forecasts.values())[0])+1, 
                                        freq=data.index.freq)[1:]
        else:
            forecast_index = range(forecast_start, forecast_start + len(list(forecasts.values())[0]))
        
        # Plot forecasts
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            ax.plot(forecast_index, forecast, label=f'{model_name} Forecast', 
                   color=self.colors[i % len(self.colors)], linewidth=2, linestyle='--')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_anomalies(self, data: Union[np.ndarray, pd.Series],
                      anomaly_scores: np.ndarray,
                      anomaly_labels: np.ndarray,
                      threshold: Optional[float] = None,
                      title: str = "Anomaly Detection",
                      **kwargs) -> Figure:
        """
        Plot time series with detected anomalies.
        
        Args:
            data: Time series data
            anomaly_scores: Anomaly scores
            anomaly_labels: Binary anomaly labels
            threshold: Anomaly threshold
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_anomalies_interactive(data, anomaly_scores, anomaly_labels, 
                                                  threshold, title, **kwargs)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1] * 1.5))
        
        if isinstance(data, pd.Series):
            time_index = data.index
            ax1.plot(time_index, data.values, color=self.colors[0], linewidth=2, label='Data')
        else:
            time_index = range(len(data))
            ax1.plot(time_index, data, color=self.colors[0], linewidth=2, label='Data')
        
        # Highlight anomalies
        anomaly_indices = np.where(anomaly_labels == 1)[0]
        if len(anomaly_indices) > 0:
            ax1.scatter([time_index[i] for i in anomaly_indices], 
                       [data[i] if isinstance(data, np.ndarray) else data.iloc[i] for i in anomaly_indices],
                       color='red', s=50, zorder=5, label='Anomalies')
        
        ax1.set_title(f"{title} - Data with Anomalies", fontweight='bold')
        ax1.set_ylabel('Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot anomaly scores
        ax2.plot(time_index, anomaly_scores, color=self.colors[1], linewidth=2, label='Anomaly Scores')
        
        if threshold is not None:
            ax2.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold ({threshold:.2f})')
        
        ax2.set_title('Anomaly Scores', fontweight='bold')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Anomaly Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_kalman_filter_results(self, observations: np.ndarray,
                                 filtered: np.ndarray,
                                 true_values: Optional[np.ndarray] = None,
                                 confidence_intervals: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                                 title: str = "Kalman Filter Results",
                                 **kwargs) -> Figure:
        """
        Plot Kalman filter results.
        
        Args:
            observations: Noisy observations
            filtered: Filtered estimates
            true_values: True values (if available)
            confidence_intervals: Confidence intervals
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if self.interactive:
            return self._plot_kalman_filter_interactive(observations, filtered, true_values,
                                                       confidence_intervals, title, **kwargs)
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        time_index = range(len(observations))
        
        # Plot observations
        ax.plot(time_index, observations, label='Observations', color=self.colors[0], 
               alpha=0.6, linewidth=1)
        
        # Plot filtered estimates
        ax.plot(time_index, filtered, label='Kalman Filter', color=self.colors[1], 
               linewidth=2)
        
        # Plot true values if available
        if true_values is not None:
            ax.plot(time_index, true_values, label='True Values', color=self.colors[2], 
                   linestyle='--', linewidth=2)
        
        # Plot confidence intervals
        if confidence_intervals is not None:
            lower, upper = confidence_intervals
            ax.fill_between(time_index, lower, upper, alpha=0.3, 
                           color=self.colors[1], label='Confidence Interval')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_analysis(self, data: Union[np.ndarray, pd.Series],
                                lags: int = 20,
                                title: str = "Correlation Analysis",
                                **kwargs) -> Figure:
        """
        Plot autocorrelation and partial autocorrelation functions.
        
        Args:
            data: Time series data
            lags: Number of lags to plot
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(self.figsize[0] * 1.5, self.figsize[1] / 2))
        
        # Autocorrelation function
        from statsmodels.tsa.stattools import acf, pacf
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        plot_acf(data, lags=lags, ax=ax1, **kwargs)
        ax1.set_title('Autocorrelation Function')
        
        plot_pacf(data, lags=lags, ax=ax2, **kwargs)
        ax2.set_title('Partial Autocorrelation Function')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def plot_distribution_analysis(self, data: Union[np.ndarray, pd.Series],
                                 title: str = "Distribution Analysis",
                                 **kwargs) -> Figure:
        """
        Plot distribution analysis of time series.
        
        Args:
            data: Time series data
            title: Plot title
            **kwargs: Additional plot parameters
            
        Returns:
            Matplotlib Figure object
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.figsize)
        
        # Histogram
        ax1.hist(data, bins=30, alpha=0.7, color=self.colors[0], edgecolor='black')
        ax1.set_title('Histogram')
        ax1.set_xlabel('Value')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(data, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot')
        ax2.grid(True, alpha=0.3)
        
        # Box plot
        ax3.boxplot(data, patch_artist=True, 
                   boxprops=dict(facecolor=self.colors[1], alpha=0.7))
        ax3.set_title('Box Plot')
        ax3.set_ylabel('Value')
        ax3.grid(True, alpha=0.3)
        
        # Rolling statistics
        if len(data) > 100:
            window = min(50, len(data) // 10)
            rolling_mean = pd.Series(data).rolling(window=window).mean()
            rolling_std = pd.Series(data).rolling(window=window).std()
            
            ax4.plot(rolling_mean, label=f'Rolling Mean (window={window})', color=self.colors[2])
            ax4.plot(rolling_std, label=f'Rolling Std (window={window})', color=self.colors[3])
            ax4.set_title('Rolling Statistics')
            ax4.set_xlabel('Time')
            ax4.set_ylabel('Value')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Insufficient data\nfor rolling statistics', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Rolling Statistics')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    # Interactive plot methods (using Plotly)
    def _plot_time_series_interactive(self, data, title, xlabel, ylabel, **kwargs):
        """Create interactive time series plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        if isinstance(data, pd.Series):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data.index, y=data.values, mode='lines', name='Data'))
        else:
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=data, mode='lines', name='Data'))
        
        fig.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            template="plotly_white"
        )
        
        return fig
    
    def _plot_components_interactive(self, data, components, title, **kwargs):
        """Create interactive components plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        fig = make_subplots(
            rows=len(components) + 1, cols=1,
            subplot_titles=['Original Data'] + [f'{name.title()} Component' for name in components.keys()],
            vertical_spacing=0.05
        )
        
        if isinstance(data, pd.Series):
            time_index = data.index
            fig.add_trace(go.Scatter(x=time_index, y=data.values, mode='lines', name='Data'), row=1, col=1)
        else:
            time_index = range(len(data))
            fig.add_trace(go.Scatter(y=data, mode='lines', name='Data'), row=1, col=1)
        
        for i, (name, component) in enumerate(components.items(), 2):
            fig.add_trace(go.Scatter(x=time_index, y=component, mode='lines', name=name), row=i, col=1)
        
        fig.update_layout(title=title, height=300 * (len(components) + 1))
        return fig
    
    def _plot_forecast_interactive(self, data, forecast, confidence_intervals, forecast_start, title, **kwargs):
        """Create interactive forecast plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        fig = go.Figure()
        
        if isinstance(data, pd.Series):
            time_index = data.index
            fig.add_trace(go.Scatter(x=time_index, y=data.values, mode='lines', name='Historical Data'))
            forecast_index = pd.date_range(start=data.index[-1], periods=len(forecast)+1, freq=data.index.freq)[1:]
        else:
            time_index = range(len(data))
            fig.add_trace(go.Scatter(y=data, mode='lines', name='Historical Data'))
            forecast_index = range(forecast_start or len(data), (forecast_start or len(data)) + len(forecast))
        
        fig.add_trace(go.Scatter(x=forecast_index, y=forecast, mode='lines', name='Forecast'))
        
        if confidence_intervals is not None:
            lower, upper = confidence_intervals
            fig.add_trace(go.Scatter(x=forecast_index, y=upper, mode='lines', line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=forecast_index, y=lower, mode='lines', line=dict(width=0), 
                                   fill='tonexty', fillcolor='rgba(0,100,80,0.2)', name='Confidence Interval'))
        
        fig.update_layout(title=title, template="plotly_white")
        return fig
    
    def _plot_model_comparison_interactive(self, data, forecasts, forecast_start, title, **kwargs):
        """Create interactive model comparison plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        fig = go.Figure()
        
        if isinstance(data, pd.Series):
            time_index = data.index
            fig.add_trace(go.Scatter(x=time_index, y=data.values, mode='lines', name='Historical Data'))
            forecast_index = pd.date_range(start=data.index[-1], periods=len(list(forecasts.values())[0])+1, freq=data.index.freq)[1:]
        else:
            time_index = range(len(data))
            fig.add_trace(go.Scatter(y=data, mode='lines', name='Historical Data'))
            forecast_index = range(forecast_start or len(data), (forecast_start or len(data)) + len(list(forecasts.values())[0]))
        
        for i, (model_name, forecast) in enumerate(forecasts.items()):
            fig.add_trace(go.Scatter(x=forecast_index, y=forecast, mode='lines', name=f'{model_name} Forecast'))
        
        fig.update_layout(title=title, template="plotly_white")
        return fig
    
    def _plot_anomalies_interactive(self, data, anomaly_scores, anomaly_labels, threshold, title, **kwargs):
        """Create interactive anomaly plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        fig = make_subplots(rows=2, cols=1, subplot_titles=[f'{title} - Data with Anomalies', 'Anomaly Scores'])
        
        if isinstance(data, pd.Series):
            time_index = data.index
            fig.add_trace(go.Scatter(x=time_index, y=data.values, mode='lines', name='Data'), row=1, col=1)
        else:
            time_index = range(len(data))
            fig.add_trace(go.Scatter(y=data, mode='lines', name='Data'), row=1, col=1)
        
        # Highlight anomalies
        anomaly_indices = np.where(anomaly_labels == 1)[0]
        if len(anomaly_indices) > 0:
            anomaly_times = [time_index[i] for i in anomaly_indices]
            anomaly_values = [data[i] if isinstance(data, np.ndarray) else data.iloc[i] for i in anomaly_indices]
            fig.add_trace(go.Scatter(x=anomaly_times, y=anomaly_values, mode='markers', 
                                   name='Anomalies', marker=dict(color='red', size=8)), row=1, col=1)
        
        fig.add_trace(go.Scatter(x=time_index, y=anomaly_scores, mode='lines', name='Anomaly Scores'), row=2, col=1)
        
        if threshold is not None:
            fig.add_hline(y=threshold, line_dash="dash", line_color="red", 
                         annotation_text=f'Threshold ({threshold:.2f})', row=2, col=1)
        
        fig.update_layout(height=600, template="plotly_white")
        return fig
    
    def _plot_kalman_filter_interactive(self, observations, filtered, true_values, confidence_intervals, title, **kwargs):
        """Create interactive Kalman filter plot using Plotly."""
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")
        
        fig = go.Figure()
        
        time_index = range(len(observations))
        
        fig.add_trace(go.Scatter(x=time_index, y=observations, mode='lines', name='Observations', opacity=0.6))
        fig.add_trace(go.Scatter(x=time_index, y=filtered, mode='lines', name='Kalman Filter'))
        
        if true_values is not None:
            fig.add_trace(go.Scatter(x=time_index, y=true_values, mode='lines', name='True Values', line=dict(dash='dash')))
        
        if confidence_intervals is not None:
            lower, upper = confidence_intervals
            fig.add_trace(go.Scatter(x=time_index, y=upper, mode='lines', line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=time_index, y=lower, mode='lines', line=dict(width=0), 
                                   fill='tonexty', fillcolor='rgba(0,100,80,0.2)', name='Confidence Interval'))
        
        fig.update_layout(title=title, template="plotly_white")
        return fig


def create_visualization_dashboard(data: Union[np.ndarray, pd.Series],
                                 components: Optional[Dict[str, np.ndarray]] = None,
                                 forecasts: Optional[Dict[str, np.ndarray]] = None,
                                 anomaly_results: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
                                 save_path: Optional[str] = None) -> List[Figure]:
    """
    Create a comprehensive visualization dashboard.
    
    Args:
        data: Time series data
        components: Time series components
        forecasts: Model forecasts
        anomaly_results: Anomaly detection results
        save_path: Path to save plots
        
    Returns:
        List of Figure objects
    """
    visualizer = TimeSeriesVisualizer()
    figures = []
    
    # Basic time series plot
    fig1 = visualizer.plot_time_series(data, title="Time Series Overview")
    figures.append(fig1)
    
    # Components plot
    if components is not None:
        fig2 = visualizer.plot_components(data, components, title="Time Series Decomposition")
        figures.append(fig2)
    
    # Distribution analysis
    fig3 = visualizer.plot_distribution_analysis(data, title="Distribution Analysis")
    figures.append(fig3)
    
    # Correlation analysis
    fig4 = visualizer.plot_correlation_analysis(data, title="Correlation Analysis")
    figures.append(fig4)
    
    # Forecast comparison
    if forecasts is not None:
        fig5 = visualizer.plot_model_comparison(data, forecasts, title="Model Comparison")
        figures.append(fig5)
    
    # Anomaly detection
    if anomaly_results is not None:
        for method, (scores, labels) in anomaly_results.items():
            fig6 = visualizer.plot_anomalies(data, scores, labels, 
                                           title=f"Anomaly Detection - {method.title()}")
            figures.append(fig6)
    
    # Save plots if path provided
    if save_path:
        for i, fig in enumerate(figures):
            fig.savefig(f"{save_path}/plot_{i+1}.png", dpi=300, bbox_inches='tight')
    
    return figures
