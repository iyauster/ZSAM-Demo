import pandas as pd
import numpy as np
from faker import Faker
import pmdarima as pm
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt
import os

def load_and_preprocess(filepath = 'data/sales_data.csv'):
    df = pd.read_csv(filepath, parse_dates = ['date'], index_col = 'date')
    df_monthly = df['units_sold'].to_frame()
    
    train_size = int(len(df_monthly) * 0.8) 
    train_data = df_monthly.iloc[:train_size]
    test_data = df_monthly.iloc[train_size:]
    
    print(f"Data split: {len(train_data)} train, {len(test_data)} test samples.")
    return train_data, test_data, df_monthly

def build_and_evaluate_models(train_data, test_data):
    last_year_train_indices = train_data.index[-12:]
    baseline_forecast_values = train_data.loc[last_year_train_indices, 'units_sold'].values
    
    n_test = len(test_data)
    baseline_forecast_values = (baseline_forecast_values.tolist() * (n_test // 12 + 1))[:n_test]
    baseline_forecast = pd.Series(baseline_forecast_values, index=test_data.index)
    
    arima_model = pm.auto_arima(train_data['units_sold'],
                                seasonal=True, m = 12, 
                                suppress_warnings = True,
                                stepwise = True,
                                trace = False) 
    
    print(f"Best ARIMA model: {arima_model.order} {arima_model.seasonal_order}")
    
    arima_forecast = pd.Series(arima_model.predict(n_periods=len(test_data)), index=test_data.index)
    baseline_mape = mean_absolute_percentage_error(test_data['units_sold'], baseline_forecast)
    arima_mape = mean_absolute_percentage_error(test_data['units_sold'], arima_forecast)
    
    improvement = (baseline_mape - arima_mape) / baseline_mape

    print("\n--- MODEL EVALUATION (m=12, Complex) ---")
    print(f"Baseline (Naive) Model MAPE: {baseline_mape * 100:.2f}%")
    print(f"ARIMA Model MAPE: {arima_mape * 100:.2f}%")
    print(f"Accuracy Improvement (Your Metric): {improvement * 100:.2f}%")
    print("------------------------------------------\n")
    
    return baseline_forecast, arima_forecast, baseline_mape, arima_mape, improvement

def plot_results(train_data, test_data, baseline_forecast, arima_forecast):
    plt.figure(figsize=(14, 8))
    plt.plot(train_data['units_sold'], label='Training Data')
    plt.plot(test_data['units_sold'], label='Actual Sales (Test)', color='orange', linewidth=2)
    plt.plot(arima_forecast, label='ARIMA Forecast (m=12)', color='green', linestyle='--', linewidth=2)
    plt.plot(baseline_forecast, label='Baseline Forecast (m=12)', color='red', linestyle=':', alpha=0.7)
    
    plt.title('ZSAM Sales Forecast: ARIMA vs. Naive Baseline', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Monthly Units Sold', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.savefig('data/forecast_comparison.png', dpi=300)
    print("Plot saved.")

if __name__ == "__main__":
    print("--- Starting ZSAM Forecast Project (Complex) ---")
    train_data, test_data, _ = load_and_preprocess()
    baseline_fc, arima_fc, base_mape, arima_mape, improv = build_and_evaluate_models(train_data, test_data)
    plot_results(train_data, test_data, baseline_fc, arima_fc)