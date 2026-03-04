import pandas as pd
import numpy as np
import os

def generate_mock_data(n_samples=1000, output_path='data/raw/toronto_housing.csv'):
    """
    Generate a mock Toronto housing dataset for development.
    
    Parameters:
    - n_samples: Number of samples to generate.
    - output_path: Path to save the generated CSV.
    """
    np.random.seed(42)
    
    # Neighborhoods (Simplified)
    neighborhoods = ['Downtown', 'North York', 'Scarborough', 'Etobicoke', 'York', 'East York']
    
    # House Types
    house_types = ['Detached', 'Semi-Detached', 'Townhouse', 'Condo']
    
    data = {
        'Property_ID': range(1, n_samples + 1),
        'Area': np.random.choice(neighborhoods, n_samples),
        'Type': np.random.choice(house_types, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'SqFt': np.random.randint(500, 5000, n_samples),
        'Lot_Size': np.random.randint(0, 5000, n_samples), # 0 for condos
        'Parking_Spaces': np.random.randint(0, 4, n_samples),
        'Year_Built': np.random.randint(1920, 2024, n_samples),
    }
    
    # Correction for Condos (usually 0 lot size)
    df = pd.DataFrame(data)
    df.loc[df['Type'] == 'Condo', 'Lot_Size'] = 0
    
    # Price Generation Logic (Simplified Linear Model with Noise)
    # Base price: 400k
    # Area multipliers
    area_weights = {'Downtown': 1.5, 'North York': 1.2, 'Scarborough': 0.8, 'Etobicoke': 1.1, 'York': 0.9, 'East York': 1.0}
    type_weights = {'Detached': 1.4, 'Semi-Detached': 1.2, 'Townhouse': 1.0, 'Condo': 0.7}
    
    base_price = 400000
    df['Price'] = base_price
    df['Price'] *= df['Area'].map(area_weights)
    df['Price'] *= df['Type'].map(type_weights)
    df['Price'] += df['SqFt'] * 200 # $200 per sqft
    df['Price'] += df['Bedrooms'] * 50000
    df['Price'] += df['Bathrooms'] * 30000
    df['Price'] += (2024 - df['Year_Built']) * -1000 # Older houses slightly cheaper if not renovated
    df['Price'] += np.random.normal(0, 50000, n_samples) # Add some noise
    
    # Ensure no negative prices
    df['Price'] = df['Price'].clip(lower=100000)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Mock data generated and saved to {output_path}")

if __name__ == "__main__":
    generate_mock_data()
