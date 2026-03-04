# Toronto Housing Price Prediction (Regression)

## Business Question
How can we accurately predict housing prices in the Toronto area based on property features such as location, size, and type, and what are the primary drivers of these valuations?

## Methods Used
- **Exploratory Data Analysis (EDA):** Analyzed feature distributions and correlations.
- **Preprocessing:** 
    - Implemented a `ColumnTransformer` to handle both numeric and categorical data.
    - Used `SimpleImputer` for missing values (median for numeric, most frequent for categorical).
    - Scaled numeric features using `StandardScaler`.
    - Encoded categorical features with `OneHotEncoder`.
- **Modeling:**
    - Compared Linear Regression, Ridge Regression, and Lasso Regression.
    - Performed hyperparameter tuning using `GridSearchCV` with 5-fold cross-validation.
- **Pipeline:** Built a robust scikit-learn `Pipeline` to ensure reproducibility and prevent data leakage.

## Metrics Table
| Metric | Value |
|--------|-------|
| RMSE   | 54,601.68 |
| MAE    | 43,598.95 |
| R²     | 0.97 |

## 3–5 Key Insights
1. **Size Matters:** Square footage is the strongest predictor of price, showing a strong positive correlation.
2. **Location Premium:** Properties in 'Downtown' and 'North York' command significantly higher prices compared to other areas.
3. **Property Type:** Detached homes have the highest valuation baseline, followed by Semi-Detached and Townhouses.
4. **Age Effect:** Newer properties generally command higher prices, though the effect is less pronounced than size or location.

## Limitations
- **Mock Data:** The current results are based on a generated mock dataset. Real-world data would introduce more noise and non-linearities.
- **Feature Set:** Important factors like school ratings, proximity to transit, and recent renovations were not included.
- **Market Dynamics:** The model does not account for temporal shifts in interest rates or seasonal housing trends.

## Future Improvements
- **Real Data Integration:** Incorporate official Toronto Open Data or Kaggle datasets.
- **Advanced Models:** Explore Gradient Boosting (XGBoost/LightGBM) for potentially better performance.
- **Geospatial Features:** Use latitude and longitude for more granular location analysis (e.g., distance to city center).

## Resume Bullet Section
- Developed a Toronto housing price prediction pipeline using Python and Scikit-Learn, achieving an R² of 0.97 on a mock dataset.
- Engineered a reusable preprocessing architecture with `ColumnTransformer` and `Pipeline` to handle mixed data types and prevent data leakage.
- Optimized model performance by conducting hyperparameter search for Ridge and Lasso regression models using `GridSearchCV`.
- Automated the end-to-end workflow (data generation, training, and evaluation) with a master execution script.

## Getting Started
1. Install dependencies: `pip install -r requirements.txt`
2. Run the full pipeline: `python main.py`
