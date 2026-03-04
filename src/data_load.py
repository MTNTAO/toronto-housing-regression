import pandas as pd
import os

def load_raw_data(file_path):
    """
    Loads the raw housing data from a CSV file.
    
    Args:
        file_path (str): The absolute path to the raw data file.
        
    Returns:
        pd.DataFrame: The loaded dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found at {file_path}")
    
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    # Test loading
    data_path = r"d:\my_app\housing_project\data\raw\toronto_housing.csv"
    try:
        data = load_raw_data(data_path)
        print("Data loaded successfully.")
        print(data.head())
    except Exception as e:
        print(f"Error: {e}")
