# debug_data.py
"""
Debug script to inspect the structure of CAMS and ERA5 NetCDF files
and understand what columns/coordinates are available.
"""
import os
import xarray as xr
import pandas as pd

def debug_netcdf(filepath, name):
    """Print detailed information about a NetCDF file."""
    print("\n" + "="*70)
    print(f"DEBUG: {name}")
    print("="*70)
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    
    try:
        ds = xr.open_dataset(filepath)
        print(f"✓ File opened successfully")
        
        print(f"\n📊 DIMENSIONS:")
        for dim, size in ds.dims.items():
            print(f"  - {dim}: {size}")
        
        print(f"\n📍 COORDINATES:")
        for coord in ds.coords:
            coord_data = ds.coords[coord]
            print(f"  - {coord}:")
            print(f"    - dtype: {coord_data.dtype}")
            print(f"    - shape: {coord_data.shape}")
            if len(coord_data.shape) == 1 and coord_data.shape[0] <= 10:
                print(f"    - values: {coord_data.values}")
            else:
                print(f"    - range: {coord_data.min().values} to {coord_data.max().values}")
        
        print(f"\n📈 DATA VARIABLES:")
        for var in ds.data_vars:
            var_data = ds[var]
            print(f"  - {var}:")
            print(f"    - dtype: {var_data.dtype}")
            print(f"    - shape: {var_data.shape}")
            print(f"    - dims: {var_data.dims}")
        
        print(f"\n🔄 CONVERTING TO DATAFRAME:")
        try:
            df = ds.to_dataframe().reset_index()
            print(f"  ✓ Conversion successful")
            print(f"  - Shape: {df.shape}")
            print(f"  - Columns: {df.columns.tolist()}")
            print(f"\n  📋 FIRST FEW ROWS:")
            print(df.head(3).to_string())
            
            print(f"\n  📊 COLUMN DTYPES:")
            for col in df.columns:
                print(f"    - {col}: {df[col].dtype}")
            
            return df
            
        except Exception as e:
            print(f"  ❌ Conversion failed: {e}")
            return None
        
    except Exception as e:
        print(f"❌ Error opening file: {e}")
        import traceback
        traceback.print_exc()
        return None


def debug_csv(filepath, name):
    """Print detailed information about a CSV file."""
    print("\n" + "="*70)
    print(f"DEBUG: {name}")
    print("="*70)
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath)
        print(f"✓ File loaded successfully")
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {df.columns.tolist()}")
        
        print(f"\n📋 FIRST FEW ROWS:")
        print(df.head(3).to_string())
        
        print(f"\n📊 COLUMN DTYPES:")
        for col in df.columns:
            print(f"  - {col}: {df[col].dtype}")
        
        # Check for datetime columns
        datetime_cols = []
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                datetime_cols.append(col)
        
        if datetime_cols:
            print(f"\n📅 DATETIME COLUMNS DETECTED:")
            for col in datetime_cols:
                print(f"  - {col}: Sample value = {df[col].iloc[0]}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Debug all data files
    print("\n" + "🔍 STARTING DATA DEBUG" + "\n")
    
    # Check CAMS
    df_cams = debug_netcdf("data/raw/cams_latest.nc", "CAMS")
    
    # Check ERA5
    df_era5 = debug_netcdf("data/raw/era5_latest.nc", "ERA5")
    
    # Check OpenAQ
    df_openaq = debug_csv("data/raw/openaq_latest.csv", "OpenAQ")
    
    # Check FIRMS
    df_firms = debug_csv("data/raw/firms_latest.csv", "FIRMS")
    
    # Check if model and features exist
    print("\n" + "="*70)
    print("DEBUG: MODEL FILES")
    print("="*70)
    
    model_path = "models/corrector_lgbm.pkl"
    features_path = "models/features.pkl"
    
    if os.path.exists(model_path):
        print(f"✓ Model found: {model_path}")
        import joblib
        try:
            model = joblib.load(model_path)
            print(f"  - Model type: {type(model)}")
        except Exception as e:
            print(f"  ❌ Could not load model: {e}")
    else:
        print(f"❌ Model not found: {model_path}")
    
    if os.path.exists(features_path):
        print(f"✓ Features found: {features_path}")
        import joblib
        try:
            features = joblib.load(features_path)
            print(f"  - Features ({len(features)}): {features}")
        except Exception as e:
            print(f"  ❌ Could not load features: {e}")
    else:
        print(f"❌ Features not found: {features_path}")
    
    print("\n" + "🔍 DEBUG COMPLETE" + "\n")