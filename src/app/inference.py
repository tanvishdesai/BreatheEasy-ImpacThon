# inference_fixed.py
"""
Batch inference that loads CAMS+ERA5 files (or dummy ones), constructs features using features.pkl,
predicts delta with saved LightGBM model, and writes predictions CSV for dashboard.

This version is robust to missing variables and will produce dummy forecast if necessary.
"""
import os
import joblib
import pandas as pd
import numpy as np

def run_inference(cams_file, era5_file, model_path="models/corrector_lgbm.pkl", out_file="data/predictions/forecast.csv"):
    if not os.path.exists(model_path):
        print("Model not found, aborting inference.")
        return
    model = joblib.load(model_path)
    features = joblib.load(os.path.join(os.path.dirname(model_path),'features.pkl'))

    # Attempt to load netcdf to DataFrame; if not found, create grid dummy
    try:
        import xarray as xr
        ds_cams = xr.open_dataset(cams_file) if os.path.exists(cams_file) else None
        ds_era5 = xr.open_dataset(era5_file) if os.path.exists(era5_file) else None
    except Exception:
        ds_cams = None
        ds_era5 = None

    # Build df_pred: if ds available, use grid; else produce few sample points
    if ds_cams is not None:
        df_cams = ds_cams.to_dataframe().reset_index()
        base = df_cams.copy()
    else:
        # create small set of forecast points
        times = pd.date_range(start=pd.Timestamp.now(), periods=24, freq='H')
        lats = [28.6,28.7]
        lons = [77.1,77.2]
        rows = []
        for t in times:
            for lat in lats:
                for lon in lons:
                    rows.append({'time':t,'latitude':lat,'longitude':lon,'pm2p5':50.0 + 10*np.random.randn()})
        base = pd.DataFrame(rows)

    # merge era5 if present
    if ds_era5 is not None:
        df_era5 = ds_era5.to_dataframe().reset_index()
        # Try merge on time/lat/lon - approximate join
        df_merged = pd.merge_asof(base.sort_values('time'), df_era5.sort_values('time'), on='time', by=['latitude','longitude'], direction='nearest', tolerance=pd.Timedelta('1H'))
        df_pred = df_merged
    else:
        df_pred = base

    # Normalize column names to expected ones
    df_pred = df_pred.rename(columns={'time':'utc_date', 'pm2p5':'cams_pm25', 'latitude':'latitude','longitude':'longitude'})
    df_pred['utc_date'] = pd.to_datetime(df_pred['utc_date'])

    # Construct feature columns expected by model (features list)
    for f in features:
        if f not in df_pred.columns:
            # create reasonable defaults
            if f == 'cams_pm25':
                df_pred[f] = df_pred.get('cams_pm25', 50.0)
            elif f in ['wind_speed','blh','t2m','precip','frp_sum_24h','latitude','longitude']:
                df_pred[f] = 0.0
            else:
                df_pred[f] = 0.0

    X_pred = df_pred[features].fillna(0.0)
    print(f"Running prediction on {len(X_pred)} rows using features: {features[:6]}...")
    try:
        delta = model.predict(X_pred)
    except Exception as e:
        print("Prediction failed:", e)
        delta = np.zeros(len(X_pred))

    df_pred['delta_pred'] = delta
    # Ensure cams_pm25 exists numeric
    if 'cams_pm25' not in df_pred.columns:
        df_pred['cams_pm25'] = 50.0

    df_pred['corrected_pm25'] = df_pred['cams_pm25'] + df_pred['delta_pred']
    df_pred['corrected_pm25'] = df_pred['corrected_pm25'].clip(lower=0)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    # Keep minimal columns for visualization
    out = df_pred[['utc_date','latitude','longitude','cams_pm25','delta_pred','corrected_pm25']].copy()
    out.to_csv(out_file, index=False)
    print(f"Saved predictions to {out_file} ({len(out)} rows)")

if __name__ == "__main__":
    run_inference("data/raw/cams_latest.nc","data/raw/era5_sample.nc")
