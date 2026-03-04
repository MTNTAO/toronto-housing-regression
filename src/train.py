import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from src.data_load import load_raw_data
from src.preprocess import get_preprocessing_pipeline
from src.features import add_features

def run_training_pipeline(data_path, output_model_dir):
    """
    Runs the full training pipeline: loading, preprocessing, modeling, and saving.
    """
    # 1. Load Data
    df = load_raw_data(data_path)
    
    # 2. Feature Engineering
    df = add_features(df)
    
    # 3. Define target and features
    target = 'Price'
    drop_cols = [target, 'Property_ID']
    X = df.drop(columns=drop_cols)
    y = df[target]
    
    # Identify numeric and categorical features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 5. Define Preprocessor
    preprocessor = get_preprocessing_pipeline(numeric_features, categorical_features)
    
    # 6. Define Models for comparison (Ridge and Lasso with Tuning)
    results = {}
    
    models = {
        'LinearRegression': Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())]),
        'Ridge': Pipeline(steps=[('preprocessor', preprocessor), ('regressor', Ridge())]),
        'Lasso': Pipeline(steps=[('preprocessor', preprocessor), ('regressor', Lasso(max_iter=10000))])
    }
    
    param_grids = {
        'LinearRegression': {},
        'Ridge': {'regressor__alpha': [0.1, 1.0, 10.0, 100.0]},
        'Lasso': {'regressor__alpha': [0.1, 1.0, 10.0, 100.0]}
    }
    
    best_models = {}
    
    for name, model_pipeline in models.items():
        print(f"Training {name}...")
        grid_search = GridSearchCV(model_pipeline, param_grids[name], cv=5, scoring='neg_root_mean_squared_error')
        grid_search.fit(X_train, y_train)
        best_models[name] = grid_search.best_estimator_
        print(f"Best params for {name}: {grid_search.best_params_}")
        print(f"Best RMSE: {-grid_search.best_score_:.2f}")

    # 7. Select and save best model (Simplified: pick Ridge for this example)
    best_model_name = 'Ridge'
    model_to_save = best_models[best_model_name]
    
    os.makedirs(output_model_dir, exist_ok=True)
    model_path = os.path.join(output_model_dir, f'best_model_{best_model_name.lower()}.joblib')
    joblib.dump(model_to_save, model_path)
    print(f"Model saved to {model_path}")
    
    return best_models, X_test, y_test

if __name__ == "__main__":
    data_path = r"d:\my_app\housing_project\data\raw\toronto_housing.csv"
    output_dir = r"d:\my_app\housing_project\outputs\models"
    run_training_pipeline(data_path, output_dir)
