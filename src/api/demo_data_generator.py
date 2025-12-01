import pandas as pd
import os
import shutil

# Create demo forecast file
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
forecast_path = os.path.join(project_root, 'data', 'predictions', 'forecast.csv')
demo_path = os.path.join(project_root, 'data', 'predictions', 'demo_forecast.csv')

if os.path.exists(forecast_path):
    print(f"Creating demo forecast from {forecast_path}")
    df = pd.read_csv(forecast_path)
    # Tweak data to make it look "demo-perfect" or just different
    # For example, increase some pollution values to trigger health warnings
    if 'corrected_pm25' in df.columns:
        df['corrected_pm25'] = df['corrected_pm25'] * 1.5

    df.to_csv(demo_path, index=False)
    print(f"Created {demo_path}")
else:
    print("Forecast file not found, cannot create demo file.")
