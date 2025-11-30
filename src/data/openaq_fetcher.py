# openaq_fetcher.py
"""
OpenAQ air quality data fetcher using V3 API.
Fetches PM2.5 measurements for Delhi, India from ground monitoring stations.

SETUP REQUIRED:
1. Register for FREE API key at: https://explore.openaq.org/register
2. After registration, get your API key from: https://explore.openaq.org/account
3. Replace YOUR_API_KEY_HERE below with your actual key

V3 API uses a different structure:
- First find locations (stations) in Delhi
- Then get measurements from each location's sensors
"""
import os
import requests
import pandas as pd
from datetime import datetime, timedelta

# HARDCODED CONFIGURATION
# GET YOUR FREE API KEY FROM: https://explore.openaq.org/register
OPENAQ_API_KEY = "c16ed10a4f14b7acff219a3842b4a3a6da3976a0a47df18d0a736e30de9d980b"  # ← REPLACE THIS WITH YOUR ACTUAL API KEY

OUTPUT_FILE = "data/raw/openaq_latest.csv"
DAYS_BACK = 2  # Fetch data from last 2 days

# Delhi coordinates for bounding box search
# Format: min_lon, min_lat, max_lon, max_lat
DELHI_BBOX = "76.8,28.2,77.8,29.0"

# V3 API base URL
BASE_URL = "https://api.openaq.org/v3"

def fetch_openaq():
    """Fetch OpenAQ air quality measurements for Delhi."""
    
    if OPENAQ_API_KEY == "YOUR_API_KEY_HERE":
        print("=" * 70)
        print("ERROR: OpenAQ API KEY not configured!")
        print("=" * 70)
        print("\nTo get real air quality data:")
        print("1. Visit: https://explore.openaq.org/register")
        print("2. Create a FREE account")
        print("3. Get your API key from: https://explore.openaq.org/account")
        print("4. Edit this file and replace 'YOUR_API_KEY_HERE' with your key")
        print("\nCreating dummy data for now...\n")
        date_from = datetime.now() - timedelta(days=DAYS_BACK)
        date_to = datetime.now()
        _write_dummy(OUTPUT_FILE, date_from, date_to)
        return
    
    # Calculate date range
    date_to = datetime.now()
    date_from = date_to - timedelta(days=DAYS_BACK)
    date_from_str = date_from.strftime("%Y-%m-%dT%H:%M:%SZ")
    date_to_str = date_to.strftime("%Y-%m-%dT%H:%M:%SZ")
    
    # API headers
    headers = {
        'X-API-Key': OPENAQ_API_KEY
    }
    
    try:
        print(f"Fetching OpenAQ data for Delhi region (last {DAYS_BACK} days)...")
        print(f"Using OpenAQ v3 API: {BASE_URL}")
        
        # Step 1: Find locations (monitoring stations) in Delhi that measure PM2.5
        print("\nStep 1: Finding PM2.5 monitoring stations in Delhi...")
        locations_url = f"{BASE_URL}/locations"
        locations_params = {
            'bbox': DELHI_BBOX,
            'parameters_id': 2,  # PM2.5 parameter ID
            'limit': 100
        }
        
        r = requests.get(locations_url, params=locations_params, headers=headers, timeout=30)
        r.raise_for_status()
        
        locations_data = r.json()
        locations = locations_data.get('results', [])
        
        if not locations:
            print(f"⚠ No PM2.5 monitoring stations found in Delhi region")
            print("Creating dummy data instead...")
            _write_dummy(OUTPUT_FILE, date_from, date_to)
            return
        
        print(f"  Found {len(locations)} monitoring stations")
        
        # Step 2: For each location, get its sensors
        all_measurements = []
        
        for i, location in enumerate(locations[:10], 1):  # Limit to first 10 locations
            location_id = location.get('id')
            location_name = location.get('name', 'Unknown')
            coords = location.get('coordinates', {})
            
            print(f"\nStep 2.{i}: Fetching data from '{location_name}' (ID: {location_id})...")
            
            try:
                # Get sensors for this location
                sensors_url = f"{BASE_URL}/locations/{location_id}/sensors"
                sensors_params = {
                    'parameters_id': 2,  # PM2.5
                    'limit': 10
                }
                
                r = requests.get(sensors_url, params=sensors_params, headers=headers, timeout=30)
                r.raise_for_status()
                
                sensors_data = r.json()
                sensors = sensors_data.get('results', [])
                
                if not sensors:
                    print(f"  No PM2.5 sensors at this location")
                    continue
                
                # Get measurements from each sensor
                for sensor in sensors[:1]:  # Just first sensor per location
                    sensor_id = sensor.get('id')
                    
                    measurements_url = f"{BASE_URL}/sensors/{sensor_id}/measurements"
                    measurements_params = {
                        'date_from': date_from_str,
                        'date_to': date_to_str,
                        'limit': 1000
                    }
                    
                    r = requests.get(measurements_url, params=measurements_params, headers=headers, timeout=30)
                    r.raise_for_status()
                    
                    measurements_data = r.json()
                    measurements = measurements_data.get('results', [])
                    
                    print(f"  Got {len(measurements)} measurements from sensor {sensor_id}")
                    
                    # DEBUG: Print first measurement structure if available
                    if measurements and i == 1:
                        print(f"  DEBUG - Sample measurement structure:")
                        print(f"  {measurements[0]}")
                    
                    # Parse measurements - FIXED DATETIME PARSING
                    for m in measurements:
                        # Try multiple possible datetime field structures
                        datetime_utc = None
                        datetime_local = None
                        
                        # Option 1: period.datetimeFrom structure (V3 API format)
                        if 'period' in m and isinstance(m['period'], dict):
                            datetime_from = m['period'].get('datetimeFrom', {})
                            if isinstance(datetime_from, dict):
                                datetime_utc = datetime_from.get('utc')
                                datetime_local = datetime_from.get('local')
                        # Option 2: datetime is a dict with utc/local
                        elif 'datetime' in m and isinstance(m['datetime'], dict):
                            datetime_utc = m['datetime'].get('utc')
                            datetime_local = m['datetime'].get('local')
                        # Option 3: datetime is a direct string
                        elif 'datetime' in m and isinstance(m['datetime'], str):
                            datetime_utc = m['datetime']
                            datetime_local = m['datetime']
                        # Option 4: separate date fields
                        elif 'date' in m:
                            if isinstance(m['date'], dict):
                                datetime_utc = m['date'].get('utc')
                                datetime_local = m['date'].get('local')
                            else:
                                datetime_utc = m['date']
                                datetime_local = m['date']
                        # Option 5: timestamp field
                        elif 'timestamp' in m:
                            datetime_utc = m['timestamp']
                            datetime_local = m['timestamp']
                        
                        # Get value - could be direct or nested
                        value = None
                        if 'value' in m:
                            if isinstance(m['value'], dict):
                                value = m['value'].get('value') or m['value'].get('v')
                            else:
                                value = m['value']
                        
                        all_measurements.append({
                            'datetime_utc': datetime_utc,
                            'datetime_local': datetime_local,
                            'location_id': location_id,
                            'location_name': location_name,
                            'sensor_id': sensor_id,
                            'city': 'Delhi',
                            'country': 'IN',
                            'latitude': coords.get('latitude'),
                            'longitude': coords.get('longitude'),
                            'parameter': 'pm25',
                            'value': value,
                            'unit': 'µg/m³'
                        })
                
            except Exception as e:
                print(f"  Error fetching from location {location_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if not all_measurements:
            print(f"\n⚠ No measurements found in date range")
            print("Delhi monitoring stations may not have reported data recently")
            print("\nCreating dummy data instead...")
            _write_dummy(OUTPUT_FILE, date_from, date_to)
            return
        
        # Create DataFrame and save
        df = pd.DataFrame(all_measurements)
        
        # Try to parse datetime columns
        for col in ['datetime_utc', 'datetime_local']:
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except:
                pass
        
        # Remove rows with null datetimes
        initial_len = len(df)
        df = df.dropna(subset=['datetime_utc'])
        if len(df) < initial_len:
            print(f"  Warning: Dropped {initial_len - len(df)} rows with missing datetime")
        
        if len(df) == 0:
            print(f"\n⚠ All measurements had invalid datetime values")
            print("Creating dummy data instead...")
            _write_dummy(OUTPUT_FILE, date_from, date_to)
            return
        
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)
        
        print(f"\n✓ OpenAQ data saved to {OUTPUT_FILE} ({len(df)} measurements)")
        print(f"  - Date range: {df['datetime_utc'].min()} to {df['datetime_utc'].max()}")
        print(f"  - Average PM2.5: {df['value'].mean():.2f} µg/m³")
        print(f"  - Unique locations: {df['location_name'].nunique()}")
        print(f"  - Min/Max PM2.5: {df['value'].min():.1f} / {df['value'].max():.1f} µg/m³")
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 401:
            print(f"\nERROR: Authentication failed (401 Unauthorized)")
            print("\n⚠ Your API key may be invalid or expired")
            print("Steps to fix:")
            print("1. Visit https://explore.openaq.org/register to sign up (free)")
            print("2. Get your API key from https://explore.openaq.org/account")
            print("3. Replace OPENAQ_API_KEY in this file with your actual key")
        else:
            print(f"\nERROR: HTTP error: {e}")
        print("\nCreating dummy data instead...")
        _write_dummy(OUTPUT_FILE, date_from, date_to)
        
    except requests.exceptions.RequestException as e:
        print(f"\nERROR: Network request failed: {e}")
        print("Check your internet connection or OpenAQ API status")
        print("API Status: https://status.openaq.org/")
        print("\nCreating dummy data instead...")
        _write_dummy(OUTPUT_FILE, date_from, date_to)
        
    except Exception as e:
        print(f"\nERROR: OpenAQ fetch failed: {e}")
        import traceback
        traceback.print_exc()
        print("\nCreating dummy data instead...")
        _write_dummy(OUTPUT_FILE, date_from, date_to)


def _write_dummy(output_file, date_from, date_to):
    """Create dummy OpenAQ data with hourly measurements."""
    
    # Create hourly time series
    times = pd.date_range(start=date_from, end=date_to, freq='h')
    
    # Create realistic PM2.5 values for Delhi (typically high)
    # Delhi PM2.5 often ranges 50-300 µg/m³
    import numpy as np
    np.random.seed(42)
    base_values = 100 + 50 * np.sin(np.arange(len(times)) * 2 * np.pi / 24)  # Daily cycle
    noise = np.random.normal(0, 20, len(times))
    pm25_values = base_values + noise
    pm25_values = np.clip(pm25_values, 20, 400)  # Keep realistic range
    
    df = pd.DataFrame({
        'datetime_utc': times,
        'datetime_local': times,  # Simplified for dummy
        'location_id': 123456,
        'location_name': 'Dummy Delhi Station',
        'sensor_id': 789,
        'city': 'Delhi',
        'country': 'IN',
        'latitude': 28.6139,
        'longitude': 77.2090,
        'parameter': 'pm25',
        'value': pm25_values,
        'unit': 'µg/m³'
    })
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    
    print(f"⚠ Dummy OpenAQ data saved to {output_file} ({len(df)} measurements)")
    print(f"  - Average PM2.5: {df['value'].mean():.2f} µg/m³")
    print("Note: This is simulated data. Configure API key to get real data.")


if __name__ == "__main__":
    fetch_openaq()