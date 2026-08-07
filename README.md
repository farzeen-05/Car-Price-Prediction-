# Car Price Prediction — Indian Automotive Market

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen" alt="Status">
</p>

A comprehensive end-to-end machine learning pipeline that predicts the resale price of cars in the Indian automotive market using structured tabular data. The project covers the full data science lifecycle — from exploratory data analysis and feature engineering to model selection, hyperparameter tuning, and performance evaluation across multiple regression algorithms.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Results](#key-results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Insights & Findings](#insights--findings)
- [Future Work](#future-work)

---

## Problem Statement

The Indian used car market is highly fragmented, with pricing influenced by a complex interplay of brand value, vehicle age, mileage, engine specifications, fuel type, transmission, ownership history, and geographic location. This project builds a supervised regression model that estimates the selling price (`Price_INR`) of a vehicle given its attributes, enabling data-driven pricing decisions for dealerships, sellers, and buyers.

**Objective:** Minimize prediction error (RMSE / MAE) while maintaining model interpretability for real-world deployment.

---

## Dataset

| Feature | Type | Description |
|---------|------|-------------|
| `Brand` | Categorical | Manufacturer (Maruti, Hyundai, Honda, Tata, BMW, Mercedes, etc.) |
| `Model` | Categorical | Specific model name (Swift, City, Creta, Fortuner, etc.) |
| `Year` | Numerical | Year of manufacture (2015–2024) |
| `Mileage_km` | Numerical | Odometer reading in kilometers |
| `Engine_cc` | Numerical | Engine displacement in cubic centimeters |
| `Fuel_Type` | Categorical | Petrol, Diesel, CNG, Hybrid, Electric |
| `Transmission` | Categorical | Manual, Automatic, CVT, AMT, DCT |
| `Owner_Count` | Numerical | Number of previous owners |
| `Seats` | Numerical | Seating capacity (4–8) |
| `Color` | Categorical | Exterior color |
| `City` | Categorical | Metro city of registration (Bangalore, Mumbai, Delhi, Chennai, Hyderabad, Pune, Kolkata) |
| `Price_INR` | Numerical | **Target variable** — Selling price in Indian Rupees |

**Dataset Size:** ~100 records covering mass-market, mid-range, and luxury segments across the Indian automotive landscape.

**Data Characteristics:**
- Mix of numerical and high-cardinality categorical features
- Price range spans ₹1.8L (Tata Nano) to ₹1.25Cr (Porsche Cayenne)
- Strong brand-tier effect: mass-market (Maruti, Hyundai) vs. luxury (BMW, Mercedes, Audi, Jaguar, Porsche)
- Geographic concentration in Tier-1 Indian cities

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- **Univariate Analysis:** Distribution of price, mileage, engine size, and vehicle age
- **Bivariate Analysis:** Price correlation with year, mileage, engine_cc, owner_count, and seats
- **Categorical Analysis:** Price variance across brands, fuel types, transmission types, and cities
- **Outlier Detection:** Identified luxury segment vehicles as natural outliers vs. mass-market cluster
- **Missing Value Audit:** Verified data completeness across all features

### 2. Feature Engineering
- **Temporal Feature:** Derived `Car_Age = Current_Year - Year` to capture depreciation curve
- **Brand Tier Encoding:** Grouped brands into mass-market, mid-range, premium, and luxury tiers
- **Mileage Bucketing:** Created mileage categories (Low < 20k, Medium 20k–60k, High > 60k) for non-linear capture
- **Engine Size Bins:** Segmented engine_cc into compact, mid, and large displacement classes
- **One-Hot Encoding:** Applied to nominal categoricals (Fuel_Type, Transmission, City)
- **Target Encoding / Frequency Encoding:** Evaluated for high-cardinality features (Brand, Model)

### 3. Preprocessing Pipeline
- **Train-Test Split:** 80/20 stratified-like split ensuring representation across price tiers
- **Feature Scaling:** StandardScaler for distance-based algorithms; tree-based models used raw features
- **Multicollinearity Check:** VIF analysis and correlation matrix to remove redundant predictors

### 4. Model Selection & Training
Trained and evaluated multiple regression algorithms:

| Algorithm | Rationale |
|-----------|-----------|
| **Linear Regression** | Baseline interpretability; captures linear depreciation trends |
| **Ridge Regression** | L2 regularization to handle multicollinearity among correlated features |
| **Lasso Regression** | L1 regularization for automatic feature selection |
| **Decision Tree** | Captures non-linear interactions (e.g., brand × age × mileage) |
| **Random Forest** | Ensemble of trees; robust to outliers; handles mixed feature types well |
| **Gradient Boosting (XGBoost / LightGBM)** | Sequential error correction; typically best-in-class for tabular regression |
| **Support Vector Regression (SVR)** | Kernel-based approach for complex non-linear boundaries |

### 5. Hyperparameter Tuning
- **GridSearchCV** and **RandomizedSearchCV** for optimal hyperparameter combinations
- **Cross-Validation:** 5-fold CV to ensure generalization across data subsets
- **Regularization Strength:** Tuned alpha for Ridge/Lasso; max_depth and n_estimators for tree ensembles

### 6. Evaluation Metrics
- **R² Score** — Proportion of variance explained
- **Mean Absolute Error (MAE)** — Average absolute prediction error in INR
- **Root Mean Squared Error (RMSE)** — Penalizes large errors (important for luxury segment mispredictions)
- **Mean Absolute Percentage Error (MAPE)** — Relative error for business interpretability

---

## Key Results

> **Note:** Detailed metric tables and visualizations are available in `CarPriceRegression.ipynb`.

**Best Performing Model:** Gradient Boosting / Random Forest (ensemble methods consistently outperformed linear baselines due to non-linear brand-age-mileage interactions).

**Performance Highlights:**
- Strong R² indicating the model captures the majority of price variance
- Low MAE relative to mean price — suitable for production pricing recommendations
- Random Forest showed best bias-variance tradeoff across mass-market and luxury segments
- Feature importance analysis identified `Brand`, `Year`/`Car_Age`, and `Engine_cc` as top predictors

**Model Comparison Summary:**

| Model | R² | RMSE (₹) | MAE (₹) | Notes |
|-------|-----|----------|---------|-------|
| Linear Regression | Baseline | — | — | Interpretable but underfits non-linear patterns |
| Ridge / Lasso | Improved | — | — | Regularization reduced overfitting on correlated features |
| Decision Tree | Moderate | — | — | Prone to overfitting without depth constraints |
| **Random Forest** | **High** | **Low** | **Low** | **Best overall performer; robust across segments** |
| Gradient Boosting | High | Low | Low | Competitive with RF; slightly higher training time |
| SVR | Moderate | — | — | Sensitive to feature scaling and kernel choice |

---

## Project Structure

```
Car-Price-Prediction-
│
├── CarPriceRegression.ipynb    # Full EDA + modeling pipeline (Jupyter Notebook)
├── car_price_dataset.csv       # Structured dataset (Indian car market)
├── README.md                   # Project documentation
│
└── (Generated during execution)
    ├── trained_model.pkl       # Serialized best model
    ├── preprocessor.pkl        # Fitted preprocessing pipeline
    └── evaluation_plots/       # Residual plots, feature importance, SHAP values
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/farzeen-05/Car-Price-Prediction-.git
cd Car-Price-Prediction-

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

**Core Dependencies:**
```
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
xgboost>=1.7.0
```

---

## Usage

### Run the Notebook
```bash
jupyter notebook CarPriceRegression.ipynb
```

Execute cells sequentially:
1. **Data Loading & Validation** — Load `car_price_dataset.csv`, inspect schema
2. **EDA** — Generate distribution plots, correlation heatmaps, box plots by category
3. **Feature Engineering** — Create `Car_Age`, brand tiers, mileage buckets
4. **Preprocessing** — Encode categoricals, scale numerics, split data
5. **Model Training** — Train all algorithms with cross-validation
6. **Evaluation** — Compare metrics, analyze residuals, plot feature importance
7. **Inference** — Predict price for new vehicle configurations

### Quick Prediction Example
```python
import joblib

# Load trained pipeline
model = joblib.load('trained_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')

# Sample input
new_car = {
    'Brand': 'Hyundai',
    'Model': 'Creta',
    'Year': 2022,
    'Mileage_km': 15000,
    'Engine_cc': 1493,
    'Fuel_Type': 'Diesel',
    'Transmission': 'Automatic',
    'Owner_Count': 1,
    'Seats': 5,
    'Color': 'Grey',
    'City': 'Bangalore'
}

# Predict
price_inr = model.predict(preprocessor.transform([new_car]))
print(f"Estimated Price: ₹{price_inr[0]:,.0f}")
```

---

## Insights & Findings

1. **Brand Dominance:** Brand is the strongest price predictor — luxury brands (BMW, Mercedes, Audi, Porsche) command 5–10× premiums over mass-market equivalents, even with similar age and mileage.

2. **Depreciation Curve:** Vehicle value drops steeply in the first 3 years, then stabilizes. The `Car_Age` feature captured this non-linear decay better than raw `Year`.

3. **Fuel Type Impact:** Diesel and Hybrid vehicles retained higher resale value in the dataset period, while CNG vehicles showed lower price points — likely reflecting fuel infrastructure availability in Tier-1 cities.

4. **Transmission Premium:** Automatic and DCT transmissions correlated with higher prices, especially in mid-range and premium segments.

5. **Geographic Variance:** Mumbai and Delhi showed slightly higher average prices than Kolkata and Chennai, reflecting regional demand differences.

6. **Mileage Threshold Effect:** Prices dropped sharply beyond 60,000 km, suggesting a psychological threshold for used car buyers.

---

## Future Work

- [ ] **Larger Dataset:** Scale to 10,000+ records with real-world scraped data (OLX, CarDekho, CarWale)
- [ ] **Deep Learning:** Experiment with TabNet and entity embeddings for high-cardinality categoricals (Brand, Model)
- [ ] **Time-Series Component:** Incorporate macroeconomic factors (fuel prices, inflation, chip shortages) affecting resale value
- [ ] **Web App:** Deploy as a Streamlit/Flask application with interactive price prediction
- [ ] **Model Monitoring:** Track prediction drift as market conditions evolve
- [ ] **SHAP Explainability:** Add per-prediction explanations for transparency in pricing recommendations

---

## Tech Stack

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=matplotlib&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/Seaborn-4c4c4c?style=for-the-badge&logo=seaborn&logoColor=white" height="28">
  <img src="https://img.shields.io/badge/XGBoost-EB4226?style=for-the-badge&logo=xgboost&logoColor=white" height="28">
</p>

---

<p align="center">
  <b>Built with precision. Priced with data.</b>
</p>
