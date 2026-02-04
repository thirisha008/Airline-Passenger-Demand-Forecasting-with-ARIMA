from airline_forecasting import AirlineForecasting

def run_with_real_data():
    """Run ARIMA analysis with real passenger data"""
    print("=== Running ARIMA Analysis with Real Airline Data ===\n")
    
    # Initialize forecaster
    forecaster = AirlineForecasting()
    
    # Load real data from CSV
    data = forecaster.load_data('passenger_data.csv')
    print(f"Loaded {len(data)} months of passenger data")
    print(f"Data range: {data.index[0].strftime('%Y-%m')} to {data.index[-1].strftime('%Y-%m')}")
    print(f"Passenger range: {data['Passengers'].min():.0f} to {data['Passengers'].max():.0f}")
    
    # Run complete analysis
    model, forecasts = forecaster.run_complete_analysis()
    
    print(f"\nForecast Summary:")
    print(f"Average monthly demand: {forecasts.mean():.0f} passengers")
    print(f"Peak forecast: {forecasts.max():.0f} passengers")
    print(f"Minimum forecast: {forecasts.min():.0f} passengers")

if __name__ == "__main__":
    run_with_real_data()