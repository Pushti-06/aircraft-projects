# Aircraft Engine Predictive Maintenance

## Remaining Useful Life (RUL) Prediction using NASA CMAPSS Dataset

## Overview
This project develops a predictive maintenance system to estimate the Remaining Useful Life (RUL) of aircraft turbofan engines using multivariate time-series sensor data from NASA’s CMAPSS dataset.
The objective is to model engine degradation behavior and predict failure timelines using machine learning techniques to support proactive maintenance planning.

## Dataset
Source: NASA CMAPSS Turbofan Engine Degradation Simulation Dataset (FD001 subset)
Each engine unit includes:
1.Engine ID
2.Operational cycle number
3.Three operational settings
4.Twenty-one sensor measurements
5.The dataset simulates run-to-failure scenarios under a single operating condition, making it suitable for baseline predictive modeling.

## Problem Statement
Given historical sensor readings for multiple aircraft engines, predict the Remaining Useful Life (RUL) at each operational cycle.
RUL is defined as:
RUL = maximum_cycle_for_engine − current_cycle
The goal is to estimate how many operational cycles remain before engine failure.

## Methodology
1.Data Preprocessing
  1.Loaded raw degradation dataset
  2.Assigned structured column labels
  3.Computed RUL for each engine
  4.Merged cycle-level data with engine-level maximum cycles
  5.Prepared supervised learning dataset

2.Feature Engineering
  1.To capture temporal degradation trends:
  2.Used raw sensor measurements as baseline features
  3.Generated rolling window mean features (window size = 5 cycles) grouped by engine
  4.Incorporated temporal smoothing to model degradation progression
  5.This improved model performance by capturing wear dynamics over time.

3.Model Development
  1.Two regression models were implemented and benchmarked:
    1.Linear Regression (baseline model)
    2.Random Forest Regressor (ensemble-based nonlinear model)

  2.Training strategy:
    1.80/20 train-test split
    2.Supervised regression framework
  
  3.Evaluation metrics:
    1.RMSE (Root Mean Squared Error)
    2.R² Score (Coefficient of Determination)

## Results
Linear Regression
RMSE: ~43.7
R²: ~0.58

Random Forest Regressor
RMSE: ~36.1
R²: ~0.71

The ensemble model significantly outperformed the linear baseline, demonstrating the presence of nonlinear degradation patterns.

## Model Interpretation
Feature importance analysis from the Random Forest model identified high-impact degradation indicators, including:
1.Sensor_11
2.Sensor_4
3.Sensor_9
These sensors exhibit strong predictive contribution toward estimating engine wear progression.

## Degradation Analysis
Lifecycle visualization confirms a monotonic decrease in RUL as operational cycles increase.
This aligns with expected mechanical wear behavior in turbofan engines and validates the dataset’s degradation structure.

## Applications
1.Predictive maintenance scheduling
2.Reliability modeling
3.Failure risk forecasting
4.Cost optimization in aerospace fleet management

## Future Improvements
1.Implement LSTM networks for sequence-aware temporal modeling
2.Apply gradient boosting methods such as XGBoost
3.Perform cross-validation-based hyperparameter tuning
4.Explore feature selection and dimensionality reduction techniques (PCA, SHAP)

## Tech Stack
1.Python
2.Pandas
3.NumPy
4.Scikit-learn
5.Matplotlib

## Key Takeaways
1.Temporal feature engineering improves predictive performance
2.Ensemble methods capture nonlinear degradation behavior effectively
3.Feature importance analysis provides interpretable maintenance insights
