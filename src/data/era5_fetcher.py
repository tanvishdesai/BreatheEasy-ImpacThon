# era5_fetcher.py
"""
ERA5 fetcher - Fully hardcoded, no config files needed.
ERA5 has a 5-day delay, so we fetch data from 7 days ago.
"""
import os
import warnings
from datetime import datetime, timedelta

# HARDCODED CONFIGURATION - NO CONFIG FILES NEEDED
CDS_URL = "https://cds.climate.copernicus.eu/api"
CDS_KEY = "f57224db-07da-489d-9709-97c1d89c27a0"

# Delhi region parameters
OUTPUT_FILE = "data/raw/era5_latest.nc"
DAYS_AGO = 7  # ERA5 has ~5 day delay, so fetch from 7 days ago to be safe
AREA = [29.0, 76.8, 28.2, 77.8]  # [North, West, South, East] for Delhi

def fetch_era5():
    """Fetch ERA5 reanalysis data for Delhi region."""
    
    # Calculate date (7 days ago to avoid data availability issues)
    target_date = datetime.now() - timedelta(days=DAYS_AGO)
    date_str = target_date.strftime("%Y-%m-%d")
    year = target_date.strftime("%Y")
    month = target_date.strftime("%m")
    day = target_date.strftime("%d")
    
    try:
        import cdsapi
    except ImportError:
        print("ERROR: cdsapi not installed. Run: pip install cdsapi")
        _write_dummy(OUTPUT_FILE, date_str, AREA)
        return

    try:
        # Initialize client with hardcoded credentials
        c = cdsapi.Client(url=CDS_URL, key=CDS_KEY)
    except Exception as e:
        print(f"ERROR: Could not create cdsapi client: {e}")
        _write_dummy(OUTPUT_FILE, date_str, AREA)
        return

    dataset = 'reanalysis-era5-single-levels'
    
    request = {
        'product_type': ['reanalysis'],
        'variable': [
            '10m_u_component_of_wind',
            '10m_v_component_of_wind',
            '2m_temperature',
            'boundary_layer_height',
            'total_precipitation'
        ],
        'year': [year],
        'month': [month],
        'day': [day],
        'time': [f"{h:02d}:00" for h in range(0, 24)],
        'data_format': 'netcdf',
        'download_format': 'unarchived',
        'area': AREA,
    }

    try:
        print(f"Requesting ERA5 data for {date_str} (Delhi region)...")
        print("This may take 2-5 minutes...")
        
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        
        c.retrieve(dataset, request, OUTPUT_FILE)
        print(f"✓ ERA5 data successfully saved to {OUTPUT_FILE}")
        
    except Exception as e:
        error_msg = str(e)
        print(f"ERROR: ERA5 retrieve failed: {e}")
        
        if "not available yet" in error_msg or "latest date available" in error_msg:
            print("\n⚠ Data not available for requested date.")
            print("ERA5 has a ~5 day delay. Trying older date...")
            # Try 10 days ago instead
            older_date = datetime.now() - timedelta(days=10)
            date_str = older_date.strftime("%Y-%m-%d")
            request['year'] = [older_date.strftime("%Y")]
            request['month'] = [older_date.strftime("%m")]
            request['day'] = [older_date.strftime("%d")]
            
            try:
                print(f"Retrying with {date_str}...")
                c.retrieve(dataset, request, OUTPUT_FILE)
                print(f"✓ ERA5 data successfully saved to {OUTPUT_FILE}")
                return
            except Exception as e2:
                print(f"ERROR: Retry also failed: {e2}")
        
        print("\nCreating dummy file instead...")
        _write_dummy(OUTPUT_FILE, date_str, AREA)

def _write_dummy(output_file, date_str, area):
    """Create a dummy NetCDF file with plausible data structure."""
    try:
        import numpy as np
        import pandas as pd
        import xarray as xr
    except ImportError:
        raise RuntimeError("Required packages missing. Install: pip install xarray numpy pandas netCDF4")

    start = datetime.fromisoformat(date_str)
    end = start + timedelta(hours=23)
    
    times = pd.date_range(start=start, end=end, freq='h')  # Updated to use 'h' instead of 'H'
    lats = np.linspace(area[2], area[0], 8)
    lons = np.linspace(area[1], area[3], 8)
    shape = (len(times), len(lats), len(lons))
    
    ds = xr.Dataset(
        {
            'u10': (('time', 'latitude', 'longitude'), np.random.randn(*shape)),
            'v10': (('time', 'latitude', 'longitude'), np.random.randn(*shape)),
            't2m': (('time', 'latitude', 'longitude'), 280 + 10*np.random.randn(*shape)),
            'blh': (('time', 'latitude', 'longitude'), 500 + 200*np.abs(np.random.randn(*shape))),
            'tp':  (('time', 'latitude', 'longitude'), np.random.rand(*shape)*1.0),
        },
        coords={'time': times, 'latitude': lats, 'longitude': lons},
        attrs={'source': 'Dummy ERA5 data', 'date': date_str, 'created': datetime.now().isoformat()}
    )
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    ds.to_netcdf(output_file)
    print(f"⚠ Dummy ERA5 saved to {output_file}")

if __name__ == "__main__":
    fetch_era5()