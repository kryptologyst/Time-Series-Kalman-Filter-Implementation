#!/usr/bin/env python3
"""
Setup script for Time Series Analysis Project

This script sets up the project environment, creates necessary directories,
and runs initial tests to ensure everything is working correctly.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"  {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"    ✓ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"    ✗ {description} failed: {e}")
        if e.stdout:
            print(f"    stdout: {e.stdout}")
        if e.stderr:
            print(f"    stderr: {e.stderr}")
        return False

def create_directories():
    """Create necessary directories."""
    print("Creating project directories...")
    
    directories = [
        "data/raw",
        "data/processed", 
        "data/cache",
        "models/checkpoints",
        "models/tensorboard",
        "logs",
        "output",
        "notebooks"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ Created {directory}/")
    
    print("Directory structure created successfully!")

def install_dependencies():
    """Install Python dependencies."""
    print("Installing Python dependencies...")
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("  ✗ requirements.txt not found")
        return False
    
    # Install dependencies
    success = run_command("pip install -r requirements.txt", "Installing dependencies")
    
    if success:
        print("Dependencies installed successfully!")
    else:
        print("Failed to install dependencies. Please check your Python environment.")
    
    return success

def run_tests():
    """Run the test suite."""
    print("Running tests...")
    
    # Check if tests directory exists
    if not Path("tests").exists():
        print("  ✗ tests directory not found")
        return False
    
    # Run tests
    success = run_command("python -m pytest tests/ -v", "Running test suite")
    
    if success:
        print("All tests passed!")
    else:
        print("Some tests failed. Check the output above for details.")
    
    return success

def run_demo():
    """Run the demo script."""
    print("Running demo script...")
    
    # Check if demo.py exists
    if not Path("demo.py").exists():
        print("  ✗ demo.py not found")
        return False
    
    # Run demo
    success = run_command("python demo.py", "Running demo")
    
    if success:
        print("Demo completed successfully!")
    else:
        print("Demo failed. Check the output above for details.")
    
    return success

def check_streamlit():
    """Check if Streamlit is available."""
    print("Checking Streamlit availability...")
    
    try:
        import streamlit
        print("  ✓ Streamlit is available")
        print(f"    Version: {streamlit.__version__}")
        return True
    except ImportError:
        print("  ✗ Streamlit not available")
        print("    Install with: pip install streamlit")
        return False

def main():
    """Main setup function."""
    print("=" * 60)
    print("TIME SERIES ANALYSIS PROJECT SETUP")
    print("=" * 60)
    
    # Check Python version
    python_version = sys.version_info
    print(f"Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version < (3, 10):
        print("⚠️  Warning: Python 3.10+ is recommended")
    
    # Create directories
    create_directories()
    
    # Install dependencies
    deps_success = install_dependencies()
    
    # Check optional dependencies
    print("\nChecking optional dependencies...")
    
    optional_deps = {
        "statsmodels": "ARIMA models",
        "prophet": "Prophet forecasting", 
        "torch": "LSTM models",
        "sklearn": "Anomaly detection",
        "plotly": "Interactive plots"
    }
    
    for package, description in optional_deps.items():
        try:
            __import__(package)
            print(f"  ✓ {package} - {description}")
        except ImportError:
            print(f"  ✗ {package} - {description} (optional)")
    
    # Check Streamlit
    streamlit_available = check_streamlit()
    
    # Run tests if dependencies were installed
    if deps_success:
        tests_success = run_tests()
        
        # Run demo if tests passed
        if tests_success:
            demo_success = run_demo()
        else:
            demo_success = False
    else:
        tests_success = False
        demo_success = False
    
    # Summary
    print("\n" + "=" * 60)
    print("SETUP SUMMARY")
    print("=" * 60)
    print(f"Directories created: ✓")
    print(f"Dependencies installed: {'✓' if deps_success else '✗'}")
    print(f"Tests passed: {'✓' if tests_success else '✗'}")
    print(f"Demo completed: {'✓' if demo_success else '✗'}")
    print(f"Streamlit available: {'✓' if streamlit_available else '✗'}")
    
    if deps_success and tests_success and demo_success:
        print("\n🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Run the Streamlit app: streamlit run app.py")
        print("2. Explore the Jupyter notebook: notebooks/complete_analysis.ipynb")
        print("3. Check the output directory for generated plots")
        print("4. Read the README.md for detailed usage instructions")
    else:
        print("\n⚠️  Setup completed with some issues.")
        print("Check the output above for details on what failed.")
        print("You may need to install missing dependencies manually.")
    
    print("\nFor help, check the README.md file or create an issue on GitHub.")

if __name__ == "__main__":
    main()
