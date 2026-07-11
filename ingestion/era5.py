import logging
import os
import requests
import zipfile
import io
from typing import Dict, Optional
import ee
from config import settings
from ingestion.gee_auth import authenticate_and_initialize_gee

logger = logging.getLogger(__name__)

def process_era5_bands(image: ee.Image) -> ee.Image:
    """Computes temperature in Celsius, relative humidity, and wind speed from ERA5-Land hourly bands.
    
    Formulas:
        Air Temp (C) = temperature_2m - 273.15
        Dewpoint Temp (C) = dewpoint_temperature_2m - 273.15
        Relative Humidity (%) = 100 * (exp((17.625 * Td) / (243.04 + Td)) / exp((17.625 * T) / (243.04 + T)))
        Wind Speed (m/s) = sqrt(u_10m^2 + v_10m^2)
    """
    t = image.select('temperature_2m').subtract(273.15).rename('air_temp')
    td = image.select('dewpoint_temperature_2m').subtract(273.15)
    
    # Relative humidity calculation
    rh = image.expression(
        "100 * (exp((17.625 * td) / (243.04 + td)) / exp((17.625 * t) / (243.04 + t)))",
        {
            't': t,
            'td': td
        }
    ).rename('humidity').clamp(0, 100)
    
    # Wind speed calculation
    wind = image.expression(
        "sqrt(u**2 + v**2)",
        {
            'u': image.select('u_component_of_wind_10m'),
            'v': image.select('v_component_of_wind_10m')
        }
    ).rename('wind_speed')
    
    return image.addBands([t, rh, wind])

def fetch_era5_data(
    bbox: list,
    start_date: str,
    end_date: str,
    output_dir: str,
    scale: int = 1000  # Default scale for ERA5 is ~9km (9000m), we download resampled to 1km to match
) -> Dict[str, str]:
    """Fetches ERA5-Land meteorological data (temperature, humidity, wind speed) from GEE.
    
    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat]
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        output_dir: Output directory path
        scale: Resolution scale in meters (default: 1000)
        
    Returns:
        dict: Mapping of band names to downloaded file paths.
    """
    logger.info(f"Fetching ERA5-Land data from {start_date} to {end_date} for bbox {bbox}...")
    
    results = {}
    if not authenticate_and_initialize_gee():
        logger.error("Could not fetch ERA5 data: GEE authentication failed.")
        return results
        
    try:
        geom = ee.Geometry.BBox(*bbox)
        
        # Load hourly collection, process bands, and compute mean composite
        collection = (
            ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
            .filterBounds(geom)
            .filterDate(start_date, end_date)
            .map(process_era5_bands)
        )
        
        composite = collection.select(['air_temp', 'humidity', 'wind_speed']).mean().clip(geom)
        
        os.makedirs(output_dir, exist_ok=True)
        
        def download_layer(image: ee.Image, band_name: str, filename: str) -> Optional[str]:
            output_path = os.path.join(output_dir, filename)
            url = image.getDownloadURL({
                'scale': scale,
                'crs': 'EPSG:4326',
                'region': geom.toGeoJSONString(),
                'format': 'GEO_TIFF'
            })
            
            logger.info(f"Downloading ERA5 {band_name} GeoTIFF...")
            response = requests.get(url, timeout=60)
            if response.status_code != 200:
                logger.error(f"Failed to download ERA5 {band_name} (HTTP {response.status_code})")
                return None
                
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                for name in z.namelist():
                    if name.endswith('.tif'):
                        with open(output_path, 'wb') as f:
                            f.write(z.read(name))
                        logger.info(f"Successfully saved ERA5 {band_name} to {output_path}")
                        return output_path
            return None

        # Download variables as individual rasters
        temp_path = download_layer(composite.select('air_temp'), 'air_temp', "era5_temp.tif")
        hum_path = download_layer(composite.select('humidity'), 'humidity', "era5_humidity.tif")
        wind_path = download_layer(composite.select('wind_speed'), 'wind_speed', "era5_wind_speed.tif")
        
        if temp_path:
            results['air_temp'] = temp_path
        if hum_path:
            results['humidity'] = hum_path
        if wind_path:
            results['wind_speed'] = wind_path
            
    except Exception as e:
        logger.error(f"Failed to retrieve ERA5 data: {e}")
        
    return results
