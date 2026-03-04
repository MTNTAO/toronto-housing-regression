import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def save_distribution_plot(y, output_path):
    plt.figure(figsize=(10, 6))
    sns.histplot(y, kde=True)
    plt.title("Housing Price Distribution")
    plt.savefig(output_path)
    plt.close()

def save_scatter_plot(y_true, y_pred, output_path):
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted Prices")
    plt.savefig(output_path)
    plt.close()

def save_residual_plot(y_true, y_pred, output_path):
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.savefig(output_path)
    plt.close()

def save_coefficient_plot(pipeline, feature_names, output_path):
    # This is slightly complex due to OneHotEncoding in pipeline
    # For simplicity, we'll try to extract what we can
    regressor = pipeline.named_steps['regressor']
    coefs = regressor.coef_
    
    # We'll just plot the top coefficients if possible
    # Note: feature_names should match the output of ColumnTransformer
    plt.figure(figsize=(12, 8))
    # Simple plot of coefficients vs indices if names are hard to match
    plt.barh(range(len(coefs)), coefs)
    plt.title("Model Coefficients")
    plt.savefig(output_path)
    plt.close()
