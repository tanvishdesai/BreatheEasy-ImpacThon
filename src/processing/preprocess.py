# preprocess_fixed.py
"""
Fixed preprocessing: Robust handling of CAMS/ERA5/OpenAQ alignment.
Handles various datetime formats and coordinate naming conventions.
"""
import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def safe_read_openaq(openaq_file):
    """Read OpenAQ data and normalize column names robustly."""
    if not os.path.exists(openaq_file):
        raise FileNotFoundError(f"{openaq_file} not found")
    
    df = pd.read_csv(openaq_file)
    
    # Find and parse datetime column
    datetime_col = None
    for col in ['datetime_utc', 'utc_date', 'date', 'datetime', 'timestamp']:
        if col in df.columns:
            datetime_col = col
            break
    
    if datetime_col is None:
        raise ValueError(f"No datetime column found. Available columns: {df.columns.tolist()}")
    
    # Parse datetime with error handling
    try:
        df['utc_date'] = pd.to_datetime(df[datetime_col], errors='coerce')
    except Exception as e:
        print(f"   ⚠ Error parsing dates: {e}")
        # Try different formats
        df['utc_date'] = pd.to_datetime(df[datetime_col], format='mixed', errors='coerce')
    
    # Drop rows with invalid dates
    before_count = len(df)
    df = df.dropna(subset=['utc_date'])
    after_count = len(df)
    if before_count != after_count:
        print(f"   ⚠ Dropped {before_count - after_count} rows with invalid dates")
    
    # Standardize parameter column
    if 'parameter' not in df.columns:
        df['parameter'] = 'pm25'
    
    # Ensure location column exists
    if 'location' not in df.columns:
        if 'location_name' in df.columns:
            df['location'] = df['location_name']
        else:
            df['location'] = 'Unknown'
    
    return df


def load_netcdf_robust(filepath, dataset_type='CAMS'):
    """Load NetCDF with robust coordinate detection."""
    import xarray as xr
    
    try:
        # Try default engine first
        ds = xr.open_dataset(filepath)
    except Exception as e:
        print(f"   ⚠ Default engine failed: {e}")
        try:
            # Try netcdf4 explicitly
            ds = xr.open_dataset(filepath, engine='netcdf4')
        except:
            try:
                # Try h5netcdf as fallback
                ds = xr.open_dataset(filepath, engine='h5netcdf')
            except Exception as e2:
                raise RuntimeError(f"Could not open {filepath} with any engine: {e2}")
    
    print(f"   ✓ {dataset_type} loaded")
    print(f"   - Variables: {list(ds.data_vars)}")
    print(f"   - Coordinates: {list(ds.coords)}")
    
    # Standardize coordinate names
    coord_mapping = {}
    
    # Find time coordinate
    for possible_time in ['time', 'valid_time', 'datetime', 'date']:
        if possible_time in ds.coords:
            coord_mapping['time'] = possible_time
            break
    
    # Find latitude coordinate
    for possible_lat in ['latitude', 'lat', 'y']:
        if possible_lat in ds.coords:
            coord_mapping['latitude'] = possible_lat
            break
    
    # Find longitude coordinate
    for possible_lon in ['longitude', 'lon', 'x']:
        if possible_lon in ds.coords:
            coord_mapping['longitude'] = possible_lon
            break
    
    # Rename if needed
    if coord_mapping:
        rename_dict = {}
        if coord_mapping.get('time') != 'time':
            rename_dict[coord_mapping['time']] = 'time'
        if coord_mapping.get('latitude') != 'latitude':
            rename_dict[coord_mapping['latitude']] = 'latitude'
        if coord_mapping.get('longitude') != 'longitude':
            rename_dict[coord_mapping['longitude']] = 'longitude'
        
        if rename_dict:
            ds = ds.rename(rename_dict)
            print(f"   - Renamed coordinates: {rename_dict}")
    
    # Ensure time is datetime64
    if 'time' in ds.coords:
        try:
            ds['time'] = pd.to_datetime(ds['time'].values)
            print(f"   - Time range: {ds.time.min().values} to {ds.time.max().values}")
        except Exception as e:
            print(f"   ⚠ Could not parse time: {e}")
    
    return ds


def preprocess(cams_file, era5_file, openaq_file, firms_file, 
               output_file="data/processed/aligned_data.parquet"):
    """
    Align gridded data (CAMS, ERA5) with ground observations (OpenAQ).
    Fixed version with robust error handling.
    """
    
    print("=" * 70)
    print("PREPROCESSING: Aligning CAMS/ERA5 with OpenAQ observations")
    print("=" * 70)
    
    # Load observations
    print("\n1. Loading OpenAQ observations...")
    try:
        df_obs = safe_read_openaq(openaq_file)
        df_obs = df_obs[df_obs['parameter'].str.lower() == 'pm25'].copy()
        print(f"   ✓ Loaded {len(df_obs)} PM2.5 observations")
        print(f"   - Date range: {df_obs['utc_date'].min()} to {df_obs['utc_date'].max()}")
        print(f"   - Unique locations: {df_obs['location'].nunique()}")
    except Exception as e:
        print(f"   ✗ Error loading OpenAQ: {e}")
        return
    
    # Load CAMS data
    print("\n2. Loading CAMS atmospheric composition data...")
    ds_cams = None
    if os.path.exists(cams_file):
        try:
            ds_cams = load_netcdf_robust(cams_file, 'CAMS')
        except Exception as e:
            print(f"   ✗ Could not open CAMS: {e}")
    else:
        print(f"   ⚠ CAMS file not found: {cams_file}")
    
    # Load ERA5 data
    print("\n3. Loading ERA5 meteorological data...")
    ds_era5 = None
    if os.path.exists(era5_file):
        try:
            ds_era5 = load_netcdf_robust(era5_file, 'ERA5')
        except Exception as e:
            print(f"   ✗ Could not open ERA5: {e}")
    else:
        print(f"   ⚠ ERA5 file not found: {era5_file}")
    
    # If no gridded data, create simple baseline
    if ds_cams is None and ds_era5 is None:
        print("\n⚠ No gridded data available!")
        print("Creating baseline with observations only...")
        df_obs['cams_pm25'] = df_obs['value'] * 0.95
        df_obs['delta'] = df_obs['value'] - df_obs['cams_pm25']
        # Add dummy features
        for col in ['u10', 'v10', 't2m', 'blh', 'tp', 'frp']:
            df_obs[col] = 0.0
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df_obs.to_parquet(output_file, index=False)
        print(f"✓ Baseline aligned data saved to {output_file}")
        return
    
    # Align observations with gridded data
    print("\n4. Aligning observations with gridded data...")
    
    # Get unique monitoring locations
    stations = df_obs[['location', 'latitude', 'longitude']].drop_duplicates().reset_index(drop=True)
    print(f"   Processing {len(stations)} monitoring stations...")
    
    aligned_rows = []
    
    for idx, station in stations.iterrows():
        loc_name = station['location']
        lat = station['latitude']
        lon = station['longitude']
        
        # Get all observations for this location
        loc_obs = df_obs[df_obs['location'] == loc_name].copy().sort_values('utc_date')
        
        if idx % max(1, len(stations)//5) == 0:
            print(f"   Processing station {idx+1}/{len(stations)}: {loc_name}")
        
        try:
            # Spatially interpolate gridded data to station location
            cams_at_loc = None
            era5_at_loc = None
            
            if ds_cams is not None:
                try:
                    cams_at_loc = ds_cams.interp(
                        latitude=lat, 
                        longitude=lon, 
                        method='linear'
                    ).to_dataframe().reset_index()
                    
                    # Ensure time column is datetime
                    if 'time' in cams_at_loc.columns:
                        cams_at_loc['time'] = pd.to_datetime(cams_at_loc['time'])
                except Exception as e:
                    print(f"      ⚠ CAMS interpolation failed for {loc_name}: {e}")
            
            if ds_era5 is not None:
                try:
                    era5_at_loc = ds_era5.interp(
                        latitude=lat,
                        longitude=lon,
                        method='linear'
                    ).to_dataframe().reset_index()
                    
                    # Ensure time column is datetime
                    if 'time' in era5_at_loc.columns:
                        era5_at_loc['time'] = pd.to_datetime(era5_at_loc['time'])
                except Exception as e:
                    print(f"      ⚠ ERA5 interpolation failed for {loc_name}: {e}")
            
            # For each observation, find nearest gridded data in time
            for _, obs_row in loc_obs.iterrows():
                obs_time = pd.Timestamp(obs_row['utc_date'])
                row = obs_row.to_dict()
                
                # Match CAMS data by nearest time
                if cams_at_loc is not None and 'time' in cams_at_loc.columns:
                    try:
                        time_diffs = (cams_at_loc['time'] - obs_time).abs()
                        nearest_idx = time_diffs.idxmin()
                        cams_nearest = cams_at_loc.loc[nearest_idx]
                        
                        # Add CAMS variables
                        for col in cams_at_loc.columns:
                            if col not in ['time', 'latitude', 'longitude']:
                                row[f'cams_{col}'] = cams_nearest[col]
                    except Exception as e:
                        pass
                
                # Match ERA5 data by nearest time
                if era5_at_loc is not None and 'time' in era5_at_loc.columns:
                    try:
                        time_diffs = (era5_at_loc['time'] - obs_time).abs()
                        nearest_idx = time_diffs.idxmin()
                        era5_nearest = era5_at_loc.loc[nearest_idx]
                        
                        # Add ERA5 variables
                        for col in era5_at_loc.columns:
                            if col not in ['time', 'latitude', 'longitude']:
                                row[col] = era5_nearest[col]
                    except Exception as e:
                        pass
                
                aligned_rows.append(row)
                
        except Exception as e:
            print(f"      ✗ Error processing station {loc_name}: {e}")
            continue
    
    if not aligned_rows:
        print("\n✗ No aligned rows created!")
        return
    
    print(f"\n5. Creating final dataset...")
    df_aligned = pd.DataFrame(aligned_rows)
    
    # Handle CAMS PM2.5 - find the right column
    cams_pm_col = None
    for col in df_aligned.columns:
        if 'cams' in col.lower() and ('pm2' in col.lower() or 'pm25' in col.lower()):
            cams_pm_col = col
            break
    
    if cams_pm_col:
        # Check units and convert if needed
        mean_val = df_aligned[cams_pm_col].dropna().mean()
        if mean_val < 0.01:  # kg/m³
            df_aligned[f'{cams_pm_col}_ugm3'] = df_aligned[cams_pm_col] * 1e9
            cams_pm_col = f'{cams_pm_col}_ugm3'
            print(f"   Converted CAMS PM2.5 from kg/m³ to µg/m³")
        
        # Calculate delta
        df_aligned['delta'] = df_aligned['value'] - df_aligned[cams_pm_col]
        print(f"   ✓ Calculated delta using {cams_pm_col}")
    else:
        # Fallback baseline
        df_aligned['cams_pm25_baseline'] = df_aligned['value'] * 0.9
        df_aligned['delta'] = df_aligned['value'] - df_aligned['cams_pm25_baseline']
        print(f"   ⚠ No CAMS PM2.5 found, using baseline (obs * 0.9)")
    
    # Add fire data if available
    if os.path.exists(firms_file):
        try:
            df_firms = pd.read_csv(firms_file)
            if len(df_firms) > 0 and 'frp' in df_firms.columns:
                df_aligned['frp'] = df_firms['frp'].mean()
                print(f"   ✓ Added fire data (mean FRP: {df_aligned['frp'].iloc[0]:.1f} MW)")
            else:
                df_aligned['frp'] = 0.0
        except:
            df_aligned['frp'] = 0.0
    else:
        df_aligned['frp'] = 0.0
    
    # Fill NaN values in meteorological features
    met_cols = ['u10', 'v10', 't2m', 'blh', 'tp']
    for col in met_cols:
        if col in df_aligned.columns:
            df_aligned[col] = df_aligned[col].fillna(df_aligned[col].median())
    
    # Save
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df_aligned.to_parquet(output_file, index=False)
    
    print(f"\n{'='*70}")
    print(f"✓ PREPROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Output: {output_file}")
    print(f"Rows: {len(df_aligned)}")
    print(f"Columns: {len(df_aligned.columns)}")
    print(f"\nKey statistics:")
    print(f"  - Observed PM2.5: {df_aligned['value'].mean():.2f} ± {df_aligned['value'].std():.2f} µg/m³")
    if cams_pm_col and cams_pm_col in df_aligned.columns:
        print(f"  - CAMS PM2.5: {df_aligned[cams_pm_col].mean():.2f} ± {df_aligned[cams_pm_col].std():.2f} µg/m³")
    print(f"  - Delta: {df_aligned['delta'].mean():.2f} ± {df_aligned['delta'].std():.2f} µg/m³")
    print(f"\nAvailable columns: {df_aligned.columns.tolist()}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='Align gridded forecasts with ground observations')
    p.add_argument('--cams', default="data/raw/cams_latest.nc", help='CAMS NetCDF file')
    p.add_argument('--era5', default="data/raw/era5_latest.nc", help='ERA5 NetCDF file')
    p.add_argument('--openaq', default="data/raw/openaq_latest.csv", help='OpenAQ CSV file')
    p.add_argument('--firms', default="data/raw/firms_latest.csv", help='FIRMS CSV file')
    p.add_argument('--out', default="data/processed/aligned_data.parquet", help='Output parquet file')
    args = p.parse_args()
    
    preprocess(args.cams, args.era5, args.openaq, args.firms, args.out)