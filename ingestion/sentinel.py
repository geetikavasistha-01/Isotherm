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

def mask_s2_clouds(image: ee.Image) -> ee.Image:
    """Masks clouds in Sentinel-2 images using QA60 band."""
    qa = image.select('QA60')
    # Bit 10: Clouds, Bit 11: Cirrus
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    
    # Both flags must be zero (indicating clear skies)
    mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    return image.updateMask(mask)

def compute_s2_indices(image: ee.Image) -> ee.Image:
    """Computes NDVI and NDBI from Sentinel-2 bands B4 (Red), B8 (NIR), and B11 (SWIR1).
    
    NDVI = (B8 - B4) / (B8 + B4)
    NDBI = (B11 - B8) / (B11 + B8)
    """
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    ndbi = image.normalizedDifference(['B11', 'B8']).rename('NDBI')
    return image.addBands([ndvi, ndbi])

def fetch_sentinel_data(
    bbox: list,
    start_date: str,
    end_date: str,
    output_dir: str,
    scale: int = 10
) -> Dict[str, str]:
    """Fetches Sentinel-2 imagery (NDVI/NDBI) and Dynamic World LULC classification.
    
    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat]
        start_date: Start date string (YYYY-MM-DD)
        end_date: End date string (YYYY-MM-DD)
        output_dir: Directory to save downloaded GeoTIFFs
        scale: Resolution scale in meters (default: 10)
        
    Returns:
        dict: Mapping of band names ('ndvi', 'ndbi', 'lulc') to their downloaded file paths.
    """
    logger.info(f"Fetching Sentinel-2 and Dynamic World data from {start_date} to {end_date}...")
    
    results = {}
    if not authenticate_and_initialize_gee():
        logger.error("Could not fetch Sentinel data: GEE authentication failed.")
        return results
        
    try:
        geom = ee.Geometry.BBox(*bbox)
        
        # 1. Fetch Sentinel-2 Indices (NDVI, NDBI)
        s2_collection = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geom)
            .filterDate(start_date, end_date)
            .map(mask_s2_clouds)
            .map(compute_s2_indices)
        )
        
        # Median composite for NDVI and NDBI
        s2_composite = s2_collection.select(['NDVI', 'NDBI']).median().clip(geom)
        
        # 2. Fetch Dynamic World LULC
        # Dynamic World contains near-real-time probabilities and labels (10m res)
        dw_collection = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(geom)
            .filterDate(start_date, end_date)
        )
        
        # Take the mode (most common class) of the 'label' band
        dw_composite = dw_collection.select('label').mode().clip(geom)
        
        # Prepare output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Download files helper
        def download_layer(image: ee.Image, band_name: str, filename: str, target_scale: int) -> Optional[str]:
            output_path = os.path.join(output_dir, filename)
            url = image.getDownloadURL({
                'scale': target_scale,
                'crs': 'EPSG:4326',
                'region': geom.toGeoJSONString(),
                'format': 'GEO_TIFF'
            })
            
            logger.info(f"Downloading Sentinel/DW {band_name} GeoTIFF...")
            response = requests.get(url, timeout=60)
            if response.status_code != 200:
                logger.error(f"Failed to download {band_name} (HTTP {response.status_code})")
                return None
                
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                for name in z.namelist():
                    if name.endswith('.tif'):
                        with open(output_path, 'wb') as f:
                            f.write(z.read(name))
                        logger.info(f"Successfully saved {band_name} to {output_path}")
                        return output_path
            return None

        # Download individual layers
        # Note: LULC (Dynamic World) is 10m. We download all at the requested scale (default 10m).
        ndvi_path = download_layer(s2_composite.select('NDVI'), 'NDVI', "sentinel_ndvi.tif", scale)
        ndbi_path = download_layer(s2_composite.select('NDBI'), 'NDBI', "sentinel_ndbi.tif", scale)
        lulc_path = download_layer(dw_composite, 'LULC', "sentinel_lulc.tif", scale)
        
        if ndvi_path:
            results['ndvi'] = ndvi_path
        if ndbi_path:
            results['ndbi'] = ndbi_path
        if lulc_path:
            results['lulc'] = lulc_path
            
    except Exception as e:
        logger.error(f"Failed to retrieve Sentinel/Dynamic World data: {e}")
        
    return results
