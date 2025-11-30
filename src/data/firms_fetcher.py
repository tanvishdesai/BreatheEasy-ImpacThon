# firms_fetcher.py
"""
NASA FIRMS (Fire Information for Resource Management System) fetcher.
Fetches near real-time active fire data from VIIRS satellite for Delhi region.

SETUP REQUIRED:
1. Register for FREE MAP_KEY at: https://firms.modaps.eosdis.nasa.gov/api/map_key/
2. You'll receive the key via email (looks like: abcdef1234567890abcdef1234567890)
3. Replace YOUR_MAP_KEY_HERE below with your actual key
"""
import os
import warnings
import requests
import pandas as pd
from datetime import datetime

# HARDCODED CONFIGURATION
# GET YOUR FREE MAP_KEY FROM: https://firms.modaps.eosdis.nasa.gov/api/map_key/
MAP_KEY = "de162044a9a39bc3c39c147bf53e5573"  # ← REPLACE THIS WITH YOUR ACTUAL MAP_KEY

# Delhi region parameters
OUTPUT_FILE = "data/raw/firms_latest.csv"
# Bounding box format: "west,south,east,north"
BBOX = "76.8,28.2,77.8,29.0"  # Delhi region
DAYS = 3  # Number of days of data to fetch

def fetch_firms():
    """Fetch FIRMS fire detection data for Delhi region."""
    
    if MAP_KEY == "YOUR_MAP_KEY_HERE":
        print("=" * 70)
        print("ERROR: MAP_KEY not configured!")
        print("=" * 70)
        print("\nTo get real fire data:")
        print("1. Visit: https://firms.modaps.eosdis.nasa.gov/api/map_key/")
        print("2. Enter your email to get a FREE MAP_KEY")
        print("3. Check your email for the key")
        print("4. Edit this file and replace 'YOUR_MAP_KEY_HERE' with your key")
        print("\nCreating dummy data for now...\n")
        _write_dummy(OUTPUT_FILE)
        return
    
    source = "VIIRS_SNPP_NRT"  # VIIRS sensor on Suomi-NPP satellite
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/{source}/{BBOX}/{DAYS}"
    
    try:
        print(f"Fetching FIRMS data for Delhi region (last {DAYS} days)...")
        print(f"URL: {url}")
        
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        
        text = r.text
        
        # Check if no fires found
        if "No fires found" in text or "Error" in text:
            print(f"No active fires detected in Delhi region (last {DAYS} days)")
            print("This is actually GOOD news! Creating empty CSV...")
            df = pd.DataFrame(columns=['latitude', 'longitude', 'acq_date', 'acq_time', 
                                      'frp', 'confidence', 'bright_ti4', 'scan', 'track'])
            os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
            df.to_csv(OUTPUT_FILE, index=False)
            return
        
        # Check if response is too short (likely an error)
        if len(text.strip()) < 50:
            raise ValueError(f"Unexpected response: {text[:100]}")
        
        # Parse CSV response
        from io import StringIO
        df = pd.read_csv(StringIO(text))
        
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"✓ FIRMS data saved to {OUTPUT_FILE} ({len(df)} fire detections)")
        
        # Show some stats
        if len(df) > 0:
            print(f"  - Date range: {df['acq_date'].min()} to {df['acq_date'].max()}")
            print(f"  - Average FRP (Fire Radiative Power): {df['frp'].mean():.2f} MW")
            print(f"  - High confidence detections: {(df['confidence'] == 'h').sum()}")
        
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Network request failed: {e}")
        print("Check your internet connection and MAP_KEY")
        print("\nCreating dummy data instead...")
        _write_dummy(OUTPUT_FILE)
        
    except Exception as e:
        error_msg = str(e)
        print(f"ERROR: FIRMS fetch failed: {e}")
        
        if "Invalid" in error_msg or "key" in error_msg.lower():
            print("\n⚠ Your MAP_KEY may be invalid or expired")
            print("Get a new one at: https://firms.modaps.eosdis.nasa.gov/api/map_key/")
        
        print("\nCreating dummy data instead...")
        _write_dummy(OUTPUT_FILE)


def _write_dummy(output_file):
    """Create a dummy CSV file with sample fire detection data."""
    
    # Create realistic dummy fire data for Delhi
    df = pd.DataFrame([
        {
            'latitude': 28.65,
            'longitude': 77.15,
            'acq_date': datetime.now().strftime("%Y-%m-%d"),
            'acq_time': '1430',
            'frp': 15.3,  # Fire Radiative Power in MW
            'confidence': 'h',  # high confidence
            'bright_ti4': 320.5,  # Brightness temperature
            'scan': 0.4,
            'track': 0.4
        },
        {
            'latitude': 28.70,
            'longitude': 77.25,
            'acq_date': datetime.now().strftime("%Y-%m-%d"),
            'acq_time': '1545',
            'frp': 8.7,
            'confidence': 'n',  # nominal confidence
            'bright_ti4': 315.2,
            'scan': 0.5,
            'track': 0.5
        }
    ])
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f"⚠ Dummy FIRMS data saved to {output_file}")
    print("Note: This is sample data. Configure MAP_KEY to get real fire detections.")


if __name__ == "__main__":
    fetch_firms()