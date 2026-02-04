import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')

class AirlineForecasting:
    def __init__(self):
        self.data = None
        self.model = None
        self.forecast_result = None
        
    def load_data(self, filepath=None):
        """Load passenger data or generate sample data"""
        if filepath:
            self.data = pd.read_csv(filepath, parse_dates=['Date'], index_col='Date')
        else:
            # Generate sample airline passenger data with trend and seasonality
            dates = pd.date_range('1949-01', '1960-12', freq='M')
            trend = np.linspace(100, 600, len(dates))
            seasonal = 50 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)
            noise = np.random.normal(0, 20, len(dates))
            passengers = trend + seasonal + noise
            
            self.data = pd.DataFrame({'Passengers': passengers}, index=dates)
        
        print(f"Data loaded: {len(self.data)} observations")
        return self.data
    
    def check_stationarity(self, series, title="Series"):
        """Perform Augmented Dickey-Fuller test for stationarity"""
        result = adfuller(series.dropna())
        print(f'\n{title} - ADF Test Results:')
        print(f'ADF Statistic: {result[0]:.6f}')
        print(f'p-value: {result[1]:.6f}')
        print(f'Critical Values: {result[4]}')
        
        if result[1] <= 0.05:
            print("Series is stationary")
            return True
        else:
            print("Series is non-stationary")
            return False
    
    def difference_series(self, series, d=1):
        """Apply differencing to make series stationary"""
        diff_series = series.copy()
        for i in range(d):
            diff_series = diff_series.diff().dropna()
        return diff_series
    
    def plot_series(self, original, differenced=None):
        """Plot original and differenced series"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Original series
        axes[0].plot(original.index, original.values)
        axes[0].set_title('Original Passenger Data')
        axes[0].set_ylabel('Passengers')
        
        # Differenced series
        if differenced is not None:
            axes[1].plot(differenced.index, differenced.values)
            axes[1].set_title('Differenced Series')
            axes[1].set_ylabel('Differenced Passengers')
        
        plt.tight_layout()
        plt.show()
    
    def plot_acf_pacf(self, series, lags=20):
        """Plot ACF and PACF for parameter identification"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 6))
        
        plot_acf(series.dropna(), lags=lags, ax=axes[0])
        plot_pacf(series.dropna(), lags=lags, ax=axes[1])
        
        plt.tight_layout()
        plt.show()
    
    def find_optimal_params(self, series, max_p=3, max_q=3):
        """Find optimal ARIMA parameters using AIC"""
        best_aic = float('inf')
        best_params = None
        
        print("\nSearching for optimal ARIMA parameters...")
        
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(series, order=(p, 1, q))
                    fitted_model = model.fit()
                    aic = fitted_model.aic
                    
                    if aic < best_aic:
                        best_aic = aic
                        best_params = (p, 1, q)
                        
                except:
                    continue
        
        print(f"Optimal parameters: ARIMA{best_params} with AIC: {best_aic:.2f}")
        return best_params
    
    def fit_model(self, order):
        """Fit ARIMA model with specified parameters"""
        self.model = ARIMA(self.data['Passengers'], order=order)
        fitted_model = self.model.fit()
        
        print(f"\nARIMA{order} Model Summary:")
        print(f"AIC: {fitted_model.aic:.2f}")
        print(f"BIC: {fitted_model.bic:.2f}")
        
        return fitted_model
    
    def evaluate_model(self, fitted_model):
        """Evaluate model performance"""
        residuals = fitted_model.resid
        
        # Ljung-Box test for residual autocorrelation
        lb_test = acorr_ljungbox(residuals, lags=10, return_df=True)
        print(f"\nLjung-Box Test p-value: {lb_test['lb_pvalue'].iloc[-1]:.4f}")
        
        if lb_test['lb_pvalue'].iloc[-1] > 0.05:
            print("Residuals appear to be white noise (good)")
        else:
            print("Residuals show autocorrelation (model may need improvement)")
        
        # Plot residuals
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Residuals plot
        axes[0,0].plot(residuals)
        axes[0,0].set_title('Residuals')
        
        # Residuals histogram
        axes[0,1].hist(residuals, bins=20)
        axes[0,1].set_title('Residuals Distribution')
        
        # ACF of residuals
        plot_acf(residuals, lags=20, ax=axes[1,0])
        axes[1,0].set_title('ACF of Residuals')
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1,1])
        axes[1,1].set_title('Q-Q Plot')
        
        plt.tight_layout()
        plt.show()
        
        return residuals
    
    def forecast_future_dates(self, fitted_model, start_date='2026-02', end_date='2027-02'):
        """Forecast for specific future dates"""
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        # Calculate months from last data point to start date
        last_date = self.data.index[-1]
        months_ahead = (start.year - last_date.year) * 12 + (start.month - last_date.month)
        
        # Calculate total steps needed
        total_months = (end.year - start.year) * 12 + (end.month - start.month) + 1
        steps_needed = months_ahead + total_months - 1
        
        # Generate forecasts
        all_forecasts = fitted_model.forecast(steps=steps_needed)
        forecast_ci = fitted_model.get_forecast(steps=steps_needed).conf_int()
        
        # Extract only the requested period
        target_forecasts = all_forecasts[months_ahead-1:months_ahead-1+total_months]
        target_ci = forecast_ci.iloc[months_ahead-1:months_ahead-1+total_months]
        
        # Create target dates
        target_dates = pd.date_range(start=start, end=end, freq='M')
        
        # Ensure arrays match in length
        min_len = min(len(target_forecasts), len(target_dates))
        target_forecasts = target_forecasts[:min_len]
        target_dates = target_dates[:min_len]
        target_ci = target_ci.iloc[:min_len]
        
        # Plot historical data and forecasts
        plt.figure(figsize=(14, 8))
        
        # Historical data (last 2 years for context)
        recent_data = self.data.loc[self.data.index >= '2024-01']
        plt.plot(recent_data.index, recent_data['Passengers'], label='Historical (2024-2026)', color='blue', linewidth=2)
        
        # Target forecasts
        plt.plot(target_dates, target_forecasts, label='Forecast (Feb 2026 - Feb 2027)', color='red', linestyle='--', linewidth=2, marker='o')
        
        # Confidence intervals
        plt.fill_between(target_dates, 
                        target_ci.iloc[:, 0], 
                        target_ci.iloc[:, 1], 
                        color='red', alpha=0.3, label='95% Confidence Interval')
        
        plt.title('Airline Passenger Demand Forecast: Feb 2026 - Feb 2027', fontsize=14)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Passengers', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        print(f"\nForecasts for {start_date} to {end_date}:")
        for date, forecast in zip(target_dates, target_forecasts):
            print(f"{date.strftime('%Y-%m')}: {forecast:.0f} passengers")
        
        return target_forecasts, target_ci, target_dates
    
    def forecast(self, fitted_model, steps=12):
        """Generate forecasts"""
        self.forecast_result = fitted_model.forecast(steps=steps)
        forecast_ci = fitted_model.get_forecast(steps=steps).conf_int()
        
        # Create forecast dates
        last_date = self.data.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                     periods=steps, freq='M')
        
        # Plot historical data and forecasts
        plt.figure(figsize=(12, 6))
        
        # Historical data
        plt.plot(self.data.index, self.data['Passengers'], label='Historical', color='blue')
        
        # Forecasts
        plt.plot(forecast_dates, self.forecast_result, label='Forecast', color='red', linestyle='--')
        
        # Confidence intervals
        plt.fill_between(forecast_dates, 
                        forecast_ci.iloc[:, 0], 
                        forecast_ci.iloc[:, 1], 
                        color='red', alpha=0.3, label='95% Confidence Interval')
        
        plt.title('Airline Passenger Demand Forecast')
        plt.xlabel('Date')
        plt.ylabel('Passengers')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Print forecast values
        print(f"\n12-Month Passenger Demand Forecast:")
        for i, (date, forecast) in enumerate(zip(forecast_dates, self.forecast_result)):
            print(f"{date.strftime('%Y-%m')}: {forecast:.0f} passengers")
        
        return self.forecast_result, forecast_ci
    
    def run_complete_analysis(self):
        """Run the complete ARIMA forecasting pipeline"""
        print("=== Airline Passenger Demand Forecasting with ARIMA ===\n")
        
        # 1. Load data
        self.load_data()
        
        # 2. Check stationarity of original series
        is_stationary = self.check_stationarity(self.data['Passengers'], "Original Series")
        
        # 3. Apply differencing if needed
        if not is_stationary:
            diff_series = self.difference_series(self.data['Passengers'], d=1)
            self.check_stationarity(diff_series, "First Differenced Series")
            
            # Plot original and differenced series
            self.plot_series(self.data['Passengers'], diff_series)
            
            # Plot ACF and PACF for parameter identification
            self.plot_acf_pacf(diff_series)
        
        # 4. Find optimal parameters
        optimal_params = self.find_optimal_params(self.data['Passengers'])
        
        # 5. Fit model
        fitted_model = self.fit_model(optimal_params)
        
        # 6. Evaluate model
        self.evaluate_model(fitted_model)
        
        # 7. Generate forecasts
        forecasts, conf_intervals = self.forecast(fitted_model, steps=12)
        
        return fitted_model, forecasts

# Run the analysis
if __name__ == "__main__":
    forecaster = AirlineForecasting()
    model, forecasts = forecaster.run_complete_analysis()