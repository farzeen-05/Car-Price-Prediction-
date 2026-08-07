# Car Price Prediction — Indian Automotive Market

&lt;p align="center"&gt;
  &lt;img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python"&gt;
  &lt;img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter"&gt;
  &lt;img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white" alt="scikit-learn"&gt;
  &lt;img src="https://img.shields.io/badge/Pandas-Data-150458?logo=pandas&logoColor=white" alt="Pandas"&gt;
  &lt;img src="https://img.shields.io/badge/Status-Complete-brightgreen" alt="Status"&gt;
&lt;/p&gt;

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
- **Mileage Bucketing:** Created mileage categories (Low &lt; 20k, Medium 20k–60k, High &gt; 60k) for non-linear capture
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

&gt; **Note:** Detailed metric tables and visualizations are available in `CarPriceRegression.ipynb`.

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
