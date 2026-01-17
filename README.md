# 🏠 House Price Prediction

### A Machine Learning project using Random Forest to estimate housing prices based on key property features.

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat&logo=python)
![Library](https://img.shields.io/badge/Library-Scikit--Learn-orange?style=flat&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-green)

## 📌 Project Overview
Real estate valuation is often tricky because it relies on a mix of "hard" metrics (square footage) and "soft" metrics (neighborhood vibe). 

In this project, I tackled the famous **Kaggle House Prices** dataset (81 columns!) to identify which features actually drive the final sale price. I built a **Random Forest Regressor** to predict prices with high accuracy.

## 📂 Dataset
The dataset is obtained from [Kaggle: House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data).

**Key Features Selected:**
*   `OverallQual`: Rates the overall material and finish of the house (1-10).
*   `GrLivArea`: Above grade (ground) living area square footage.
*   `GarageCars`: Size of garage in car capacity.
*   `TotalBsmtSF`: Total square feet of basement area.
*   `YearBuilt`: Original construction date.
*   `Neighborhood`: Physical locations within Ames city limits.

## 🛠️ Feature Engineering & Selection
With 81 columns available, Feature Selection was critical.
1.  **Correlation Matrix:** I identified the top numerical predictors. `OverallQual` had the highest correlation (~0.79).
2.  **Handling Categorical Data:** Used **One-Hot Encoding** (`pd.get_dummies`) to convert the `Neighborhood` column into machine-readable binary columns.
3.  **Experimentation:** I tested adding `FullBath` to the model. Interestingly, **Sales Error increased** slightly. This proved that `FullBath` was redundant (highly correlated with `GrLivArea`), so I excluded it to keep the model efficient.

## 📊 Visual Insights
<img width="888" height="786" alt="Correlation Heatmap with SalePrice variable" src="https://github.com/user-attachments/assets/37e73576-211d-4d57-86fa-ae940eed5ccc" />
<img width="1180" height="739" alt="Price distribution by neighborhood" src="https://github.com/user-attachments/assets/c18f61a1-3e7a-4905-abae-c9807d44c260" />
<img width="870" height="545" alt="Does having a pool increase value" src="https://github.com/user-attachments/assets/1f1d7735-84bf-4503-908b-232039e74ba6" />
<img width="870" height="545" alt="Do newer houses cost more" src="https://github.com/user-attachments/assets/1976a36a-e857-4dd3-b534-f091ca6e64e3" />

*   **Neighborhood Mattered:** A boxplot analysis showed massive price disparities based purely on location (e.g., *NoRidge* vs. *MeadowV*).
*   **Pools are Noise:** 99% of houses had 0 PoolArea, making it a useless feature for general price prediction.

## 🤖 Model Performance
**Algorithm:** Random Forest Regressor (`n_estimators=100`)

**Results:**
*   **Mean Absolute Error (MAE):** ~$18,258
    *   *Interpretation:* On average, the model's prediction is within $18k of the actual sale price. Given the average house price is ~$180k, this is a variance of roughly **10%**.

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/JusChillin96/house-price-prediction.git
