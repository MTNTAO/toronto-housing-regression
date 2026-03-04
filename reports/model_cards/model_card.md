# Model Card: Toronto Housing Price Predictor

## Dataset
- **Name:** Toronto Housing Dataset (Mock)
- **Features:** Area, Type, Bedrooms, Bathrooms, SqFt, Lot_Size, Parking_Spaces, Year_Built, Property_Age, Total_Rooms, SqFt_per_Bedroom.
- **Target:** Price (CAD)

## Model Type
- **Algorithm:** Ridge Regression (Linear model with L2 regularization)
- **Hyperparameters:** `alpha=1.0` (selected via GridSearchCV)

## Metrics
- **RMSE:** 54,601.68
- **MAE:** 43,598.95
- **R²:** 0.97

## Top Drivers
1. **SqFt:** Strongest positive impact on price.
2. **Area_Downtown:** Significant premium for central locations.
3. **Type_Detached:** Highest price multiplier among property types.
4. **Bedrooms:** Incremental value per additional bedroom.

## Limitations
- Model trained on synthetic data; coefficients and performance metrics may not reflect current Toronto market realities.
- Assumes linear relationships between features and price, which may oversimplify complex urban dynamics.
- Lacks external economic indicators (e.g., BOC interest rates, inflation).

## Intended Use
- Educational demonstration of a machine learning regression pipeline.
- Preliminary tool for understanding general housing value trends in a simplified Toronto context.
