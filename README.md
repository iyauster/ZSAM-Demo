# ZSAM Inventory Forecasting Model

### Project Objective

This project analyzes historical sales data for ZSAM-model inventory to develop a high-accuracy forecasting model. The objective is to move beyond a simple, naive forecasting method (which was inaccurate) and implement a statistical model (ARIMA) to improve inventory management and reduce carrying costs.

### Executive Summary: Key Results

The primary goal was to improve forecast accuracy. Success was measured by comparing the Mean Absolute Percentage Error (MAPE) of the new model against the existing baseline model.

The multi-seasonal ARIMA model **outperformed the baseline by 25.11%**.

| Model | Forecast Method | MAPE |
| :--- | :--- | :--- |
| **Baseline** | Naive Seasonal (m=12) | 11.04% |
| **ARIMA** | `auto_arima` (m=12, multi-seasonal) | **8.27%** |
| **Improvement** | --- | **25.11%** |

### Methodology

1.  **Data Preprocessing:** The 4-column sales data (`sales_data.csv`) was loaded and into a monthly time series.
2.  **Baseline Model:** A naive seasonal forecast was established as the baseline. This model simply predicts that the sales for a given month will be the same as the sales from that same month in the previous year.
3.  **ARIMA Model:** The `pmdarima` (auto-ARIMA) library was used to analyze the training data and automatically find the best-fit seasonal ARIMA model. The model successfully identified the primary 12-month (m=12) seasonality as well as more complex, multi seasonal patterns in the data.
4.  **Evaluation:** Both models were used to predict the final 20% of the dataset (the test set). The MAPE for both forecasts was calculated against the actual sales data to produce the final 25.11% improvement metric.

### Technical Stack

  * Python 3.11
  * `pandas`
  * `numpy`
  * `pmdarima`
  * `scikit-learn` (for MAPE metric)
  * `matplotlib` (for visualization)

### How to Run

1.  Ensure all requirements are installed (see `requirements.txt`).
2.  Run the main script from the command line:
    ```bash
    python run_forecast.py
    ```
3.  The script will:
      * Load and split the data.
      * Build and evaluate both models.
      * Print the final MAPE comparison to the console.
      * Save a plot of the results (`forecast_comparison.png`) to the `/data` directory.