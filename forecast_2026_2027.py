from airline_forecasting import AirlineForecasting
import pandas as pd
import numpy as np

def create_current_data():
    """Create data up to Jan 2026 for realistic forecasting"""
    dates = pd.date_range('2020-01', '2026-01', freq='M')
    n = len(dates)
    
    base = 500
    trend = np.linspace(0, 200, n)
    seasonal = 100 * np.sin(2 * np.pi * np.arange(n) / 12)
    covid_impact = np.where((dates >= '2020-03') & (dates <= '2021-12'), -300, 0)
    
    recovery = np.zeros(n)
    recovery_mask = dates >= '2022-01'
    recovery[recovery_mask] = np.linspace(0, 150, recovery_mask.sum())
    
    noise = np.random.normal(0, 30, n)
    passengers = base + trend + seasonal + covid_impact + recovery + noise
    passengers = np.maximum(passengers, 50)
    
    return pd.DataFrame({'Passengers': passengers.astype(int)}, index=dates)

def forecast_2026_2027():
    """Forecast from Feb 2026 to Feb 2027"""
    print("=== Forecasting Feb 2026 to Feb 2027 ===\n")
    
    # Create realistic current data
    current_data = create_current_data()
    current_data.to_csv('current_passenger_data.csv', index_label='Date')
    
    # Initialize forecaster
    forecaster = AirlineForecasting()
    forecaster.load_data('current_passenger_data.csv')
    
    print(f"Latest data: {current_data.index[-1].strftime('%Y-%m')} - {current_data.iloc[-1,0]} passengers")
    
    # Find optimal parameters and fit model
    optimal_params = forecaster.find_optimal_params(forecaster.data['Passengers'])
    fitted_model = forecaster.fit_model(optimal_params)
    
    # Forecast Feb 2026 to Feb 2027
    target_forecasts, target_ci, target_dates = forecaster.forecast_future_dates(
        fitted_model, start_date='2026-02', end_date='2027-02'
    )
    
    print(f"\nSummary for Feb 2026 - Feb 2027:")
    print(f"Average monthly demand: {target_forecasts.mean():.0f} passengers")
    print(f"Peak month: {target_forecasts.max():.0f} passengers")
    print(f"Lowest month: {target_forecasts.min():.0f} passengers")
    
    return target_forecasts

if __name__ == "__main__":
    forecasts = forecast_2026_2027()