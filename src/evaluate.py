import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.data_load import load_raw_data
from src.features import add_features
from src.viz import save_distribution_plot, save_scatter_plot, save_residual_plot

def evaluate_best_model(model_path, data_path, report_dir, fig_dir):
    """
    Evaluates the saved model and generates metrics and figures.
    """
    # Load Model
    model = joblib.load(model_path)
    
    # Load and Prepare Data
    df = load_raw_data(data_path)
    df = add_features(df)
    
    target = 'Price'
    X = df.drop(columns=[target, 'Property_ID'])
    y = df[target]
    
    # Predict
    y_pred = model.predict(X)
    
    # Calculate Metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    
    print("Evaluation Metrics:")
    for m, v in metrics.items():
        print(f"{m}: {v:.2f}")
    
    # Generate Visualizations
    os.makedirs(fig_dir, exist_ok=True)
    save_distribution_plot(y, os.path.join(fig_dir, "price_distribution.png"))
    save_scatter_plot(y, y_pred, os.path.join(fig_dir, "actual_vs_predicted.png"))
    save_residual_plot(y, y_pred, os.path.join(fig_dir, "residual_plot.png"))
    
    # Save metrics to a file
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "metrics.txt"), "w") as f:
        for m, v in metrics.items():
            f.write(f"{m}: {v:.2f}\n")
            
    # Save predictions
    pred_df = pd.DataFrame({'Actual': y, 'Predicted': y_pred})
    pred_dir = r"d:\my_app\housing_project\outputs\predictions"
    os.makedirs(pred_dir, exist_ok=True)
    pred_df.to_csv(os.path.join(pred_dir, "test_predictions.csv"), index=False)
    
    return metrics

if __name__ == "__main__":
    model_p = r"d:\my_app\housing_project\outputs\models\best_model_ridge.joblib"
    data_p = r"d:\my_app\housing_project\data\raw\toronto_housing.csv"
    rep_d = r"d:\my_app\housing_project\reports"
    fig_d = r"d:\my_app\housing_project\reports\figures"
    evaluate_best_model(model_p, data_p, rep_d, fig_d)
