import pandas as pd

def add_features(df):
    """
    Applies feature engineering to the housing dataset.
    
    Args:
        df (pd.DataFrame): The input dataframe.
    
    Returns:
        pd.DataFrame: The dataframe with added features.
    """
    df = df.copy()
    
    # Example feature: Age of property at time of record
    # Assuming 'current' year for this mock is 2024
    df['Property_Age'] = 2024 - df['Year_Built']
    
    # Example feature: Total rooms (simplified)
    df['Total_Rooms'] = df['Bedrooms'] + df['Bathrooms']
    
    # Interaction: SqFt per Bedroom
    df['SqFt_per_Bedroom'] = df['SqFt'] / (df['Bedrooms'].replace(0, 1))
    
    return df
