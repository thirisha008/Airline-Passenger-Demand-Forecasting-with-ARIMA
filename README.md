# Airline Passenger Demand Forecasting with ARIMA

## Problem Statement
An airline company seeks to forecast monthly passenger demand to optimize aircraft allocation, workforce planning, and route scheduling. This project implements a complete ARIMA forecasting pipeline to handle non-stationary time series data.

## Features
- **Stationarity Testing**: Augmented Dickey-Fuller test to identify non-stationary data
- **Differencing**: Automatic differencing to achieve stationarity
- **Parameter Selection**: Grid search to find optimal ARIMA(p,d,q) parameters using AIC
- **Model Evaluation**: Residual analysis and Ljung-Box test for model validation
- **Forecasting**: 12-month ahead passenger demand predictions with confidence intervals
- **Visualization**: Comprehensive plots for data analysis and forecast results

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run with sample data
```python
python airline_forecasting.py
```

### Option 2: Run with real airline data
```python
python demo.py
```

### Option 3: Use as a module
```python
from airline_forecasting import AirlineForecasting

forecaster = AirlineForecasting()
forecaster.load_data('your_data.csv')  # or None for sample data
model, forecasts = forecaster.run_complete_analysis()
```

## Data Format
CSV file with columns:
- `Date`: Date in YYYY-MM-DD format
- `Passengers`: Number of passengers (integer)

## Output
The system provides:
- Stationarity test results
- Optimal ARIMA parameters
- Model performance metrics
- 12-month passenger demand forecasts
- Confidence intervals for predictions
- Comprehensive visualizations

## Key Components

### 1. Stationarity Analysis
- ADF test for trend detection
- First differencing to achieve stationarity

### 2. Parameter Selection
- Grid search over p and q parameters
- AIC-based model selection

### 3. Model Validation
- Residual analysis
- Ljung-Box test for autocorrelation
- Q-Q plots for normality

### 4. Forecasting
- Point forecasts with confidence intervals
- Visual comparison with historical data

## Example Results
The model typically identifies ARIMA(2,1,1) or ARIMA(0,1,1) as optimal for airline passenger data, providing reliable forecasts for operational planning.

## Requirements
- Python 3.7+
- pandas
- numpy
- matplotlib
- statsmodels
- scipy