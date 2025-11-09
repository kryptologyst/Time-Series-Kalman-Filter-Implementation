"""
Configuration Management and Logging System

This module provides comprehensive configuration management and logging
functionality for the time series analysis project.
"""

import os
import yaml
import json
import logging
import logging.config
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
import sys

logger = logging.getLogger(__name__)


@dataclass
class LoggingConfig:
    """Configuration for logging system."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_handler: bool = True
    console_handler: bool = True
    log_file: str = "logs/time_series_analysis.log"
    max_file_size: int = 10485760  # 10MB
    backup_count: int = 5


@dataclass
class DataConfig:
    """Configuration for data processing."""
    data_dir: str = "data"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    cache_dir: str = "data/cache"
    max_cache_size: int = 1000
    default_chunk_size: int = 10000


@dataclass
class ModelConfig:
    """Configuration for model training and inference."""
    model_dir: str = "models"
    checkpoint_dir: str = "models/checkpoints"
    tensorboard_dir: str = "models/tensorboard"
    save_best_only: bool = True
    monitor_metric: str = "val_loss"
    patience: int = 10
    min_delta: float = 0.001


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""
    style: str = "seaborn-v0_8"
    figsize: tuple = (12, 8)
    dpi: int = 300
    interactive: bool = True
    save_format: str = "png"
    color_palette: str = "Set1"


@dataclass
class AppConfig:
    """Main application configuration."""
    project_name: str = "Time Series Analysis"
    version: str = "1.0.0"
    debug: bool = False
    random_seed: int = 42
    logging: LoggingConfig = LoggingConfig()
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    visualization: VisualizationConfig = VisualizationConfig()


class ConfigManager:
    """
    Configuration manager for the time series analysis project.
    
    This class handles loading, saving, and managing configuration files
    in YAML and JSON formats.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "config/config.yaml"
        self.config: Optional[AppConfig] = None
        self._load_config()
    
    def _load_config(self) -> None:
        """Load configuration from file."""
        config_file = Path(self.config_path)
        
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    if config_file.suffix.lower() == '.yaml' or config_file.suffix.lower() == '.yml':
                        config_dict = yaml.safe_load(f)
                    else:
                        config_dict = json.load(f)
                
                # Convert nested dictionaries to dataclass instances
                if 'logging' in config_dict:
                    config_dict['logging'] = LoggingConfig(**config_dict['logging'])
                if 'data' in config_dict:
                    config_dict['data'] = DataConfig(**config_dict['data'])
                if 'model' in config_dict:
                    config_dict['model'] = ModelConfig(**config_dict['model'])
                if 'visualization' in config_dict:
                    config_dict['visualization'] = VisualizationConfig(**config_dict['visualization'])
                
                self.config = AppConfig(**config_dict)
                logger.info(f"Loaded configuration from {self.config_path}")
                
            except Exception as e:
                logger.error(f"Error loading configuration: {e}")
                self.config = AppConfig()
        else:
            logger.warning(f"Configuration file not found: {self.config_path}. Using defaults.")
            self.config = AppConfig()
            self.save_config()
    
    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            path: Path to save configuration file
        """
        save_path = path or self.config_path
        config_file = Path(save_path)
        
        # Create directory if it doesn't exist
        config_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            config_dict = asdict(self.config)
            
            with open(config_file, 'w') as f:
                if config_file.suffix.lower() == '.yaml' or config_file.suffix.lower() == '.yml':
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                else:
                    json.dump(config_dict, f, indent=2)
            
            logger.info(f"Saved configuration to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def get_config(self) -> AppConfig:
        """Get current configuration."""
        return self.config
    
    def update_config(self, **kwargs) -> None:
        """
        Update configuration parameters.
        
        Args:
            **kwargs: Configuration parameters to update
        """
        if self.config is None:
            self.config = AppConfig()
        
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                logger.warning(f"Unknown configuration parameter: {key}")
    
    def create_directories(self) -> None:
        """Create necessary directories based on configuration."""
        if self.config is None:
            return
        
        directories = [
            self.config.data.data_dir,
            self.config.data.raw_data_dir,
            self.config.data.processed_data_dir,
            self.config.data.cache_dir,
            self.config.model.model_dir,
            self.config.model.checkpoint_dir,
            self.config.model.tensorboard_dir,
            Path(self.config.logging.log_file).parent
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
        
        logger.info("Created necessary directories")


class LoggerSetup:
    """
    Logger setup and configuration.
    
    This class handles the configuration of the logging system
    with file and console handlers.
    """
    
    def __init__(self, config: LoggingConfig):
        """
        Initialize logger setup.
        
        Args:
            config: Logging configuration
        """
        self.config = config
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        # Create log directory
        log_file_path = Path(self.config.log_file)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Configure logging
        logging_config = {
            'version': 1,
            'disable_existing_loggers': False,
            'formatters': {
                'standard': {
                    'format': self.config.format
                },
                'detailed': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
                }
            },
            'handlers': {
                'console': {
                    'class': 'logging.StreamHandler',
                    'level': self.config.level,
                    'formatter': 'standard',
                    'stream': 'ext://sys.stdout'
                },
                'file': {
                    'class': 'logging.handlers.RotatingFileHandler',
                    'level': self.config.level,
                    'formatter': 'detailed',
                    'filename': self.config.log_file,
                    'maxBytes': self.config.max_file_size,
                    'backupCount': self.config.backup_count
                }
            },
            'loggers': {
                '': {  # Root logger
                    'handlers': [],
                    'level': self.config.level,
                    'propagate': False
                }
            }
        }
        
        # Add handlers based on configuration
        handlers = []
        if self.config.console_handler:
            handlers.append('console')
        if self.config.file_handler:
            handlers.append('file')
        
        logging_config['loggers']['']['handlers'] = handlers
        
        # Apply configuration
        logging.config.dictConfig(logging_config)
        
        logger.info("Logging system initialized")
    
    def get_logger(self, name: str) -> logging.Logger:
        """
        Get a logger instance.
        
        Args:
            name: Logger name
            
        Returns:
            Logger instance
        """
        return logging.getLogger(name)


class PerformanceMonitor:
    """
    Performance monitoring and metrics collection.
    
    This class provides functionality for monitoring performance
    metrics and logging them.
    """
    
    def __init__(self, logger: logging.Logger):
        """
        Initialize performance monitor.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger
        self.metrics: Dict[str, Any] = {}
        self.start_times: Dict[str, datetime] = {}
    
    def start_timer(self, operation: str) -> None:
        """
        Start timing an operation.
        
        Args:
            operation: Operation name
        """
        self.start_times[operation] = datetime.now()
        self.logger.debug(f"Started timing operation: {operation}")
    
    def end_timer(self, operation: str) -> float:
        """
        End timing an operation and return duration.
        
        Args:
            operation: Operation name
            
        Returns:
            Duration in seconds
        """
        if operation not in self.start_times:
            self.logger.warning(f"No start time found for operation: {operation}")
            return 0.0
        
        duration = (datetime.now() - self.start_times[operation]).total_seconds()
        self.metrics[f"{operation}_duration"] = duration
        
        self.logger.info(f"Operation '{operation}' completed in {duration:.4f} seconds")
        del self.start_times[operation]
        
        return duration
    
    def log_metric(self, name: str, value: Any, level: str = "INFO") -> None:
        """
        Log a metric value.
        
        Args:
            name: Metric name
            value: Metric value
            level: Log level
        """
        self.metrics[name] = value
        
        if level.upper() == "DEBUG":
            self.logger.debug(f"Metric '{name}': {value}")
        elif level.upper() == "INFO":
            self.logger.info(f"Metric '{name}': {value}")
        elif level.upper() == "WARNING":
            self.logger.warning(f"Metric '{name}': {value}")
        elif level.upper() == "ERROR":
            self.logger.error(f"Metric '{name}': {value}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get all collected metrics."""
        return self.metrics.copy()
    
    def save_metrics(self, filepath: str) -> None:
        """
        Save metrics to file.
        
        Args:
            filepath: Path to save metrics
        """
        try:
            with open(filepath, 'w') as f:
                json.dump(self.metrics, f, indent=2, default=str)
            
            self.logger.info(f"Metrics saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving metrics: {e}")


def setup_logging(config_path: Optional[str] = None) -> tuple[ConfigManager, LoggerSetup, PerformanceMonitor]:
    """
    Setup logging system with configuration.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Tuple of (ConfigManager, LoggerSetup, PerformanceMonitor)
    """
    # Load configuration
    config_manager = ConfigManager(config_path)
    config = config_manager.get_config()
    
    # Create directories
    config_manager.create_directories()
    
    # Setup logging
    logger_setup = LoggerSetup(config.logging)
    logger = logger_setup.get_logger(__name__)
    
    # Setup performance monitoring
    performance_monitor = PerformanceMonitor(logger)
    
    logger.info(f"Initialized {config.project_name} v{config.version}")
    
    return config_manager, logger_setup, performance_monitor


def create_default_config() -> None:
    """Create default configuration file."""
    config_manager = ConfigManager()
    config_manager.save_config()
    print(f"Created default configuration at {config_manager.config_path}")


def load_config_from_dict(config_dict: Dict[str, Any]) -> AppConfig:
    """
    Load configuration from dictionary.
    
    Args:
        config_dict: Configuration dictionary
        
    Returns:
        AppConfig instance
    """
    # Convert nested dictionaries to dataclass instances
    if 'logging' in config_dict:
        config_dict['logging'] = LoggingConfig(**config_dict['logging'])
    if 'data' in config_dict:
        config_dict['data'] = DataConfig(**config_dict['data'])
    if 'model' in config_dict:
        config_dict['model'] = ModelConfig(**config_dict['model'])
    if 'visualization' in config_dict:
        config_dict['visualization'] = VisualizationConfig(**config_dict['visualization'])
    
    return AppConfig(**config_dict)


# Example usage and testing
if __name__ == "__main__":
    # Setup logging
    config_manager, logger_setup, performance_monitor = setup_logging()
    
    # Get logger
    logger = logger_setup.get_logger(__name__)
    
    # Test performance monitoring
    performance_monitor.start_timer("test_operation")
    
    # Simulate some work
    import time
    time.sleep(0.1)
    
    duration = performance_monitor.end_timer("test_operation")
    
    # Log some metrics
    performance_monitor.log_metric("test_metric", 42.0)
    performance_monitor.log_metric("test_string", "Hello World")
    
    # Save metrics
    performance_monitor.save_metrics("logs/test_metrics.json")
    
    logger.info("Configuration and logging system test completed")
