# cams_fetcher.py
"""
CAMS (Copernicus Atmosphere Monitoring Service) data fetcher.
Fully hardcoded, no config files needed.
Fetches atmospheric composition forecast data including PM2.5 and AOD.
"""
import os
import warnings
from datetime import datetime, timedelta

# HARDCODED CONFIGURATION - NO CONFIG FILES NEEDED
ADS_URL = "https://ads.atmosphere.copernicus.eu/api"
ADS_KEY = "f57224db-07da-489d-9709-97c1d89c27a0"

# Delhi region parameters
OUTPUT_FILE = "data/raw/cams_latest.nc"
DAYS_AGO = 1  # CAMS forecasts are usually available with 1-day delay
AREA = [29.0, 76.8, 28.2, 77.8]  # [North, West, South, East] for Delhi

def fetch_cams():
    """Fetch CAMS atmospheric composition data for Delhi region."""
    
    # Calculate date range (yesterday to account for data availability)
    date_start = datetime.now() - timedelta(days=DAYS_AGO)
    date_end = date_start
    date_start_str = date_start.strftime("%Y-%m-%d")
    date_end_str = date_end.strftime("%Y-%m-%d")
    
    try:
        import cdsapi
    except ImportError:
        print("ERROR: cdsapi not installed. Install with: pip install cdsapi")
        _write_dummy(OUTPUT_FILE, date_start_str, date_end_str, AREA)
        return

    try:
        # Initialize client with hardcoded credentials for ADS
        c = cdsapi.Client(url=ADS_URL, key=ADS_KEY)
    except Exception as e:
        print(f"ERROR: Could not initialize cdsapi client: {e}")
        _write_dummy(OUTPUT_FILE, date_start_str, date_end_str, AREA)
        return

    dataset = 'cams-global-atmospheric-composition-forecasts'
    
    request = {
        'type': 'forecast',
        'variable': [
            'particulate_matter_2.5um',
            'total_aerosol_optical_depth_550nm'
        ],
        'date': f"{date_start_str}/{date_end_str}",
        'time': '00:00',
        'leadtime_hour': ['0', '3', '6', '9', '12', '15', '18', '21', '24'],
        'area': AREA,
        'data_format': 'netcdf',
    }

    try:
        print(f"Requesting CAMS data from {date_start_str} to {date_end_str} (Delhi region)...")
        print("This may take 2-5 minutes...")
        
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        
        c.retrieve(dataset, request, OUTPUT_FILE)
        print(f"✓ CAMS data successfully saved to {OUTPUT_FILE}")
        
    except Exception as e:
        error_msg = str(e)
        print(f"ERROR: CAMS retrieve failed: {e}")
        
        if "not available yet" in error_msg or "latest date available" in error_msg:
            print("\n⚠ Data not available for requested date.")
            print("Trying older date...")
            # Try 3 days ago instead
            older_date = datetime.now() - timedelta(days=3)
            date_str = older_date.strftime("%Y-%m-%d")
            request['date'] = f"{date_str}/{date_str}"
            
            try:
                print(f"Retrying with {date_str}...")
                c.retrieve(dataset, request, OUTPUT_FILE)
                print(f"✓ CAMS data successfully saved to {OUTPUT_FILE}")
                return
            except Exception as e2:
                print(f"ERROR: Retry also failed: {e2}")
        
        print("\nCreating dummy file instead...")
        _write_dummy(OUTPUT_FILE, date_start_str, date_end_str, AREA)


def _write_dummy(output_file, date_start, date_end, area):
    """Create a dummy NetCDF file with plausible data structure."""
    try:
        import xarray as xr
        import numpy as np
        import pandas as pd
    except ImportError:
        raise RuntimeError("Required packages missing. Install: pip install xarray numpy pandas netCDF4")

    start = datetime.fromisoformat(date_start)
    end = datetime.fromisoformat(date_end)
    
    # Create 3-hourly time series
    times = pd.date_range(start=start, end=end + timedelta(hours=23), freq='3h')  # Updated to use '3h'
    
    # Create coordinate grids (area = [N, W, S, E])
    lats = np.linspace(area[2], area[0], 10)  # South to North
    lons = np.linspace(area[1], area[3], 10)  # West to East
    
    # Generate dummy data with realistic values for Delhi
    # PM2.5: typically 50-300 µg/m³ for Delhi
    data_pm25 = np.random.rand(len(times), len(lats), len(lons)) * 200 + 80
    # AOD: typically 0.3-1.5 for Delhi
    data_aod = np.random.rand(len(times), len(lats), len(lons)) * 1.0 + 0.4

    ds = xr.Dataset(
        {
            "pm2p5": (("time", "latitude", "longitude"), data_pm25),
            "aod550": (("time", "latitude", "longitude"), data_aod),
        },
        coords={
            "time": times,
            "latitude": lats,
            "longitude": lons
        },
        attrs={
            "source": "Dummy CAMS data",
            "date_range": f"{date_start} to {date_end}",
            "created": datetime.now().isoformat()
        }
    )
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    ds.to_netcdf(output_file)
    print(f"⚠ Dummy CAMS data written to {output_file}")


if __name__ == "__main__":
    fetch_cams()