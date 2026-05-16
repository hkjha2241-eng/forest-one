import pandas as pd
import numpy as np
import ee
import glob
import os
import requests
from datetime import timedelta

# 1. Initialize Google Earth Engine
try:
    ee.Initialize(project='forest-one')
except Exception:
    ee.Authenticate()
    ee.Initialize(project='forest-one')

def get_weather(lat, lon, date_str):
    """Fetch historical weather data using Open-Meteo (Free, no API key needed)."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": date_str,
        "end_date": date_str,
        "daily": "temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max",
        "timezone": "auto"
    }
    try:
        response = requests.get(url, params=params).json()
        temp = response['daily']['temperature_2m_max'][0]
        humidity = response['daily']['relative_humidity_2m_mean'][0] 
        wind = response['daily']['wind_speed_10m_max'][0]
        return temp, humidity, wind
    except:
        return None, None, None

def get_gee_data(lat, lon, date_str):
    """Fetch NDVI and Elevation from Google Earth Engine."""
    try:
        point = ee.Geometry.Point([lon, lat])
        
        # Elevation
        elev_img = ee.Image('USGS/SRTMGL1_003')
        elev = elev_img.reduceRegion(ee.Reducer.first(), point, 250).get('elevation').getInfo()
        
        # NDVI
        end_date = str(pd.to_datetime(date_str) + timedelta(days=16))[:10]
        collection = ee.ImageCollection('MODIS/061/MOD13Q1') \
            .filterDate(date_str, end_date) \
            .filterBounds(point)
        ndvi_img = collection.select('NDVI').mean()
        ndvi = ndvi_img.reduceRegion(ee.Reducer.first(), point, 250).get('NDVI').getInfo()
        
        if ndvi is not None:
            ndvi = ndvi / 10000.0
            
        return ndvi, elev
    except:
        return None, None

# 2. Load Raw Fire Data
raw_folder = "../data/raw/"
all_files = glob.glob(os.path.join(raw_folder, "*.csv"))

if not all_files:
    print(f"Error: No CSV files found in {raw_folder}")
    exit()

dfs = []
for f in all_files:
    df = pd.read_csv(f)
    df['acq_date'] = pd.to_datetime(df['acq_date'], errors='coerce').dt.strftime('%Y-%m-%d')
    df = df.dropna(subset=['acq_date'])
    dfs.append(df)

fire = pd.concat(dfs, ignore_index=True)
fire = fire[['latitude', 'longitude', 'acq_date']].drop_duplicates()
fire['fire_label'] = 1

# 3. Generate Non-Fire Points (Same location, 6 months prior)
non_fire_list = []
for idx, row in fire.iterrows():
    lat = row['latitude']
    lon = row['longitude']
    
    fire_date = pd.to_datetime(row['acq_date'])
    non_fire_date = (fire_date - pd.Timedelta(days=180)).strftime('%Y-%m-%d')
    
    non_fire_list.append([lat, lon, non_fire_date, 0])

non_fire = pd.DataFrame(non_fire_list, columns=['latitude', 'longitude', 'acq_date', 'fire_label'])

# 4. Combine and Sample Data
all_points = pd.concat([fire, non_fire], ignore_index=True)
sample_size = 3000

if len(all_points) > sample_size:
    all_points = all_points.sample(n=sample_size, random_state=42).reset_index(drop=True)

print(f"Starting extraction for {len(all_points)} records...")

# 5. Extract Environmental Features
results = []
for i, row in all_points.iterrows():
    lat = row['latitude']
    lon = row['longitude']
    date_str = row['acq_date']
    
    ndvi, elev = get_gee_data(lat, lon, date_str)
    temp, humidity, wind = get_weather(lat, lon, date_str)
    
    results.append({
        'latitude': lat,
        'longitude': lon,
        'acq_date': date_str,
        'fire_label': row['fire_label'],
        'ndvi': ndvi,
        'elevation': elev,
        'temperature': temp,
        'humidity': humidity,
        'wind_speed': wind
    })
    
    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(all_points)} records")

# 6. Clean and Save Data
final_df = pd.DataFrame(results)
final_df = final_df.dropna()

output_path = "../data/processed/final_dataset_with_weather.csv"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
final_df.to_csv(output_path, index=False)

print(f"Extraction complete. Saved {len(final_df)} valid records to {output_path}")