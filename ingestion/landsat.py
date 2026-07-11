import logging
import os
import requests
import zipfile
import io
from typing import Optional
import ee
from config import settings
from ingestion.gee_auth import authenticate_and_initialize_gee

logger = logging.getLogger(__name__)

def mask_landsat_clouds(image: ee.Image) -> ee.Image:
    """Masks clouds and cloud shadows in Landsat 8 Level 2 images using QA_PIXEL."""
    qa = image.select('QA_PIXEL')
    # Bit 3: Cloud, Bit 4: Cloud Shadow
    cloud_shadow_mask = 1 << 4
    cloud_mask = 1 << 3
    
    # Both bits should be 0 (indicating clear conditions)
    mask = qa.bitwiseAnd(cloud_shadow_mask).eq(0).And(qa.bitwiseAnd(cloud_mask).eq(0))
    return image.updateMask(mask)

def calculate_lst_celsius(image: ee.Image) -> ee.Image:
    """Calculates Land Surface Temperature (LST) in Celsius from Landsat 8 ST_B10 band.
    
    Formula: ST_B10 * 0.00341802 + 149.0 - 273.15 = ST_B10 * 0.00341802 - 124.15
    """
    lst = image.select('ST_B10').multiply(0.00341802).subtract(124.15)
    return image.addBands(lst.rename('LST'))

def fetch_landsat_lst(
    bbox: list,
    start_date: str,
    end_date: str,
    output_dir: str,
    scale: int = 30
) -> Optional[str]:
    """Fetches Landsat 8 LST, aggregates (median composite), and downloads as GeoTIFF.
    
    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat]
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        output_dir: Directory where the output GeoTIFF will be stored
        scale: Resolution scale in meters (default: 30)
        
    Returns:
        str: Path to the downloaded GeoTIFF file, or None if failed.
    """
    logger.info(f"Fetching Landsat 8 LST from {start_date} to {end_date} for bbox {bbox}...")
    
    if not authenticate_and_initialize_gee():
        logger.error("Could not fetch Landsat LST: GEE authentication failed.")
        return None
        
    try:
        geom = ee.Geometry.BBox(*bbox)
        
        # Load Landsat 8 collection
        collection = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .filterBounds(geom)
            .filterDate(start_date, end_date)
            .map(mask_landsat_clouds)
            .map(calculate_lst_celsius)
        )
        
        # Take the median composite to reduce cloud artifacts
        composite = collection.select('LST').median()
        
        # Clip to geometry
        composite = composite.clip(geom)
        
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "landsat_lst.tif")
        
        # Fetch download URL
        url = composite.getDownloadURL({
            'scale': scale,
            'crs': 'EPSG:4326',
            'region': geom.toGeoJSONString(),
            'format': 'GEO_TIFF'
        })
        
        logger.info("Downloading Landsat LST GeoTIFF from Earth Engine...")
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            logger.error(f"Failed GEE download request (HTTP {response.status_code}): {response.text}")
            return None
            
        # GEE returns a ZIP archive containing the GeoTIFF
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            for name in z.namelist():
                if name.endswith('.tif'):
                    with open(output_path, 'wb') as f:
                        f.write(z.read(name))
                    logger.info(f"Successfully downloaded Landsat LST to {output_path}")
                    return output_path
                    
        logger.error("Could not find GeoTIFF inside GEE ZIP response.")
        return None
        
    except Exception as e:
        logger.error(f"Failed to fetch Landsat 8 LST: {e}")
        return None
