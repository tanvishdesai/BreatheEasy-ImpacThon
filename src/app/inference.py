# inference.py - WORKING VERSION
"""
Inference pipeline that works with actual CAMS data structure.
Handles valid_time coordinate and model feature requirements.
"""
import os
import joblib
import pandas as pd
import numpy as np
import xarray as xr
import warnings
warnings.filterwarnings('ignore')


def load_cams_data(filepath):
    """Load CAMS data and handle its specific structure."""
    print(f"\n📂 Loading CAMS data from {filepath}...")
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        return None
    
    try:
        ds = xr.open_dataset(filepath)
        print(f"✓ CAMS file opened")
        
        # CAMS has a 2D valid_time coordinate - we need to extract it properly
        # Convert to dataframe
        df = ds.to_dataframe().reset_index()
        
        print(f"  - Shape: {df.shape}")
        print(f"  - Columns: {df.columns.tolist()}")
        
        # Use valid_time as the time column
        if 'valid_time' in df.columns:
            df['time'] = pd.to_datetime(df['valid_time'])
            print(f"✓ Using valid_time as time coordinate")
        elif 'forecast_reference_time' in df.columns:
            df['time'] = pd.to_datetime(df['forecast_reference_time'])
            print(f"✓ Using forecast_reference_time as time coordinate")
        else:
            print(f"⚠️  No time coordinate found, using current time")
            df['time'] = pd.Timestamp.now()
        
        # Convert PM2.5 from kg/m³ to µg/m³
        if 'pm2p5' in df.columns:
            mean_val = df['pm2p5'].mean()
            if mean_val < 0.01:  # It's in kg/m³
                df['pm2p5'] = df['pm2p5'] * 1e9  # Convert to µg/m³
                print(f"✓ Converted PM2.5: kg/m³ → µg/m³")
        
        # Keep only necessary columns
        keep_cols = ['time', 'latitude', 'longitude', 'pm2p5', 'aod550']
        keep_cols = [c for c in keep_cols if c in df.columns]
        df = df[keep_cols].copy()
        
        # Remove duplicates (from 2D time coordinate)
        df = df.drop_duplicates(subset=['time', 'latitude', 'longitude'], keep='first')
        
        print(f"✓ Processed CAMS data: {df.shape}")
        print(f"  - Time range: {df['time'].min()} to {df['time'].max()}")
        print(f"  - PM2.5 range: {df['pm2p5'].min():.1f} to {df['pm2p5'].max():.1f} µg/m³")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading CAMS: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_era5_data(filepath):
    """Load ERA5 data if available."""
    print(f"\n📂 Loading ERA5 data from {filepath}...")
    
    if not os.path.exists(filepath):
        print(f"⚠️  File not found: {filepath}")
        return None
    
    try:
        ds = xr.open_dataset(filepath, engine='netcdf4')
        df = ds.to_dataframe().reset_index()
        
        # Normalize column names
        if 'valid_time' in df.columns:
            df = df.rename(columns={'valid_time': 'time'})
        
        df['time'] = pd.to_datetime(df['time'])
        
        print(f"✓ Processed ERA5 data: {df.shape}")
        return df
        
    except Exception as e:
        print(f"⚠️  Could not load ERA5: {e}")
        print(f"  Continuing without ERA5 data...")
        return None


def load_openaq_data(filepath):
    """Load OpenAQ observations for location mapping."""
    print(f"\n📂 Loading OpenAQ data from {filepath}...")
    
    if not os.path.exists(filepath):
        print(f"⚠️  File not found: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath)
        
        # Get unique monitoring stations
        stations = df[['location_id', 'location_name', 'sensor_id', 'latitude', 'longitude']].drop_duplicates()
        
        print(f"✓ Loaded {len(stations)} monitoring stations")
        return stations
        
    except Exception as e:
        print(f"⚠️  Could not load OpenAQ: {e}")
        return None


def load_firms_data(filepath):
    """Load FIRMS fire data."""
    print(f"\n📂 Loading FIRMS data from {filepath}...")
    
    if not os.path.exists(filepath):
        print(f"⚠️  File not found: {filepath}")
        return None
    
    try:
        df = pd.read_csv(filepath)
        
        if len(df) > 0 and 'frp' in df.columns:
            avg_frp = df['frp'].mean()
            print(f"✓ Loaded FIRMS data: {len(df)} fires, avg FRP = {avg_frp:.2f} MW")
            return avg_frp
        else:
            print(f"⚠️  No fires detected")
            return 0.0
            
    except Exception as e:
        print(f"⚠️  Could not load FIRMS: {e}")
        return 0.0


def prepare_features(df, model_features, stations_df=None, avg_frp=0.0):
    """
    Prepare features matching what the model expects.
    Model expects: ['location_id', 'sensor_id', 'latitude', 'longitude', 'cams_pm25_baseline', 'frp']
    """
    print(f"\n🔧 Preparing features for model...")
    print(f"  Model expects: {model_features}")
    
    df = df.copy()
    
    # Rename pm2p5 to cams_pm25_baseline (what model expects)
    if 'pm2p5' in df.columns:
        df['cams_pm25_baseline'] = df['pm2p5']
    elif 'cams_pm25' in df.columns:
        df['cams_pm25_baseline'] = df['cams_pm25']
    else:
        df['cams_pm25_baseline'] = 50.0  # Default
    
    # Add fire radiative power
    df['frp'] = avg_frp
    
    # Add location and sensor IDs
    if stations_df is not None and len(stations_df) > 0:
        # Use the first station as default
        default_location_id = stations_df['location_id'].iloc[0]
        default_sensor_id = stations_df['sensor_id'].iloc[0]
    else:
        # Use dummy IDs
        default_location_id = 12345
        default_sensor_id = 67890
    
    df['location_id'] = default_location_id
    df['sensor_id'] = default_sensor_id
    
    # Ensure all model features exist
    for feature in model_features:
        if feature not in df.columns:
            if feature in ['latitude', 'longitude']:
                continue  # Should already exist
            else:
                df[feature] = 0.0
                print(f"  ⚠️  Added missing feature '{feature}' = 0.0")
    
    # Select only model features
    X = df[model_features].copy()
    
    # Fill any NaN values
    X = X.fillna(0.0)
    
    print(f"✓ Feature matrix ready: {X.shape}")
    print(f"\n  Sample features:")
    print(X.head(2).to_string())
    
    return X, df


def run_inference(cams_file="data/raw/cams_latest.nc",
                  era5_file="data/raw/era5_latest.nc",
                  openaq_file="data/raw/openaq_latest.csv",
                  firms_file="data/raw/firms_latest.csv",
                  model_path="models/corrector_lgbm.pkl",
                  out_file="data/predictions/forecast.csv"):
    """
    Complete inference pipeline.
    """
    
    print("="*70)
    print("🚀 BREATHEEASY INFERENCE PIPELINE")
    print("="*70)
    
    # 1. Load model
    print(f"\n1️⃣  Loading model...")
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first!")
        return
    
    try:
        model = joblib.load(model_path)
        features_path = os.path.join(os.path.dirname(model_path), 'features.pkl')
        model_features = joblib.load(features_path)
        print(f"✓ Model loaded")
        print(f"  Features needed: {model_features}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # 2. Load CAMS data
    df_cams = load_cams_data(cams_file)
    if df_cams is None:
        print("❌ Cannot proceed without CAMS data")
        return
    
    # 3. Load ERA5 (optional)
    df_era5 = load_era5_data(era5_file)
    
    # 4. Merge CAMS and ERA5 if available
    if df_era5 is not None:
        print(f"\n3️⃣  Merging CAMS + ERA5...")
        try:
            # Round coordinates for matching
            df_cams['lat_r'] = df_cams['latitude'].round(1)
            df_cams['lon_r'] = df_cams['longitude'].round(1)
            df_era5['lat_r'] = df_era5['latitude'].round(1)
            df_era5['lon_r'] = df_era5['longitude'].round(1)
            
            # Merge
            df_merged = pd.merge_asof(
                df_cams.sort_values('time'),
                df_era5.sort_values('time'),
                on='time',
                by=['lat_r', 'lon_r'],
                direction='nearest',
                tolerance=pd.Timedelta('3H'),
                suffixes=('', '_era5')
            )
            
            # Clean up
            df_merged = df_merged.drop(columns=['lat_r', 'lon_r', 'latitude_era5', 'longitude_era5'], errors='ignore')
            df_pred = df_merged
            print(f"✓ Merged: {df_pred.shape}")
        except Exception as e:
            print(f"⚠️  Merge failed: {e}, using CAMS only")
            df_pred = df_cams
    else:
        df_pred = df_cams
        print(f"\n3️⃣  Using CAMS data only")
    
    # 5. Load auxiliary data
    stations_df = load_openaq_data(openaq_file)
    avg_frp = load_firms_data(firms_file)
    
    # 6. Prepare features
    X, df_full = prepare_features(df_pred, model_features, stations_df, avg_frp)
    
    # 7. Run prediction
    print(f"\n4️⃣  Running predictions...")
    try:
        delta_pred = model.predict(X)
        print(f"✓ Predictions complete!")
        print(f"  Delta range: {delta_pred.min():.2f} to {delta_pred.max():.2f} µg/m³")
        print(f"  Mean delta: {delta_pred.mean():.2f} µg/m³")
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        delta_pred = np.zeros(len(X))
        print(f"  Using zero delta as fallback")
    
    # 8. Calculate corrected PM2.5
    df_full['delta_pred'] = delta_pred
    df_full['cams_pm25'] = df_full['cams_pm25_baseline']  # For output consistency
    df_full['corrected_pm25'] = df_full['cams_pm25'] + df_full['delta_pred']
    df_full['corrected_pm25'] = df_full['corrected_pm25'].clip(lower=0)
    
    # 9. Prepare output
    print(f"\n5️⃣  Saving forecast...")
    
    # Rename time to utc_date for dashboard
    df_full = df_full.rename(columns={'time': 'utc_date'})
    
    # Select output columns
    output_cols = ['utc_date', 'latitude', 'longitude', 'cams_pm25', 'delta_pred', 'corrected_pm25']
    output_cols = [c for c in output_cols if c in df_full.columns]
    
    df_output = df_full[output_cols].copy()
    
    # Remove duplicates
    df_output = df_output.drop_duplicates(subset=['utc_date', 'latitude', 'longitude'], keep='first')
    
    # Sort by time
    df_output = df_output.sort_values('utc_date')
    
    # Save
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    df_output.to_csv(out_file, index=False)
    
    print(f"✓ Forecast saved: {out_file}")
    print(f"\n📊 Forecast Summary:")
    print(f"  Rows: {len(df_output)}")
    print(f"  Time range: {df_output['utc_date'].min()} to {df_output['utc_date'].max()}")
    print(f"  Unique times: {df_output['utc_date'].nunique()}")
    print(f"  Unique locations: {len(df_output[['latitude', 'longitude']].drop_duplicates())}")
    print(f"  PM2.5 statistics:")
    print(f"    - CAMS baseline: {df_output['cams_pm25'].mean():.1f} µg/m³")
    print(f"    - Corrected: {df_output['corrected_pm25'].mean():.1f} µg/m³")
    print(f"    - Range: {df_output['corrected_pm25'].min():.1f} - {df_output['corrected_pm25'].max():.1f} µg/m³")
    
    print("\n" + "="*70)
    print("✅ INFERENCE COMPLETE!")
    print("="*70)
    print("\nRun dashboard with: streamlit run src/app/dashboard.py")


if __name__ == "__main__":
    run_inference()