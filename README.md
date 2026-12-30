# 🏠 EstateIQ — Bengaluru House Price Prediction

## Project Overview

EstateIQ is an end-to-end Machine Learning application that estimates residential property prices in Bengaluru based on location, property area, bedrooms, bathrooms and balconies.

The application uses an XGBoost Regression model integrated with a user-friendly Streamlit frontend.

## Key Features

- Property price prediction in INR lakhs
- Location-based price estimation
- Interactive Streamlit interface
- Real-time model inference
- Automated input encoding and feature scaling

## Machine Learning Workflow

1. Data Understanding
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Outlier Treatment
6. One-Hot Encoding
7. Feature Scaling
8. Model Training and Comparison
9. Log Transformation
10. Cross-Validation
11. Hyperparameter Tuning
12. Model Serialization
13. Streamlit Application Development

## Algorithms Explored

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- XGBoost Regressor

**Selected Algorithm:** XGBoost with Log Transformation.

## Model Performance

The initial XGBoost model with log-transformed target values achieved:

| Evaluation Metric | Score |
|---|---:|
| MAE | 31.55 |
| RMSE | 77.30 |
| R² Score | 0.6299 |

Log transformation improved the observed R² score from 0.5148 to 0.6299.

These are exploratory test results, not independently validated performance estimates.

## Technology Stack

Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | XGBoost | Streamlit | Pickle | Jupyter Notebook

## Dataset

Bengaluru House Price Dataset

https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data

## Project Structure

```text
EstateIQ/
├── app.py
├── house_model.pkl
├── scaler.pkl
├── columns.pkl
├── requirements.txt
└── README.md
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Limitations

- Predictions are based on historical property data.
- Estimated prices may differ significantly from actual market prices.
- The model is intended for educational purposes, not professional property valuation.

## Developer

**Raghav Maheshwari**

MCA Student | Aspiring AI/ML Engineer

GitHub: https://github.com/raghavm822

LinkedIn: https://www.linkedin.com/in/raghav-maheshwari-b0435721a/
