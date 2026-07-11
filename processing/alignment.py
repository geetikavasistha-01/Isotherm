import logging
import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
import geopandas as gpd
from pyproj import Transformer
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

def define_target_grid(
    bbox: List[float],
    resolution: float = 30.0,
    target_crs: str = "EPSG:32643"  # UTM Zone 43N for Delhi-NCR
) -> Dict:
    """Calculates the target transform, shape, and extent in the target projection.
    
    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat] in EPSG:4326
        resolution: Grid cell size in meters (default: 30.0)
        target_crs: Destination Coordinate Reference System
        
    Returns:
        dict: Containing 'transform', 'width', 'height', 'crs', and projected extent.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    
    # Project bounding box corners to target CRS
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    min_x, min_y = transformer.transform(min_lon, min_lat)
    max_x, max_y = transformer.transform(max_lon, max_lat)
    
    # Determine width and height
    width = int(np.ceil((max_x - min_x) / resolution))
    height = int(np.ceil((max_y - min_y) / resolution))
    
    # Adjust max_x and max_y to match exactly width/height steps
    max_x = min_x + width * resolution
    max_y = min_y + height * resolution
    
    # Create top-left origin transform (dy is negative in north-up rasters)
    transform = rasterio.transform.from_origin(min_x, max_y, resolution, resolution)
    
    return {
        "transform": transform,
        "width": width,
        "height": height,
        "crs": target_crs,
        "extent": [min_x, min_y, max_x, max_y]
    }

def align_raster(
    src_path: str,
    dst_path: str,
    grid_def: Dict,
    resampling: Resampling = Resampling.bilinear,
    nodata_val: float = -9999.0
) -> bool:
    """Reprojects and resamples a single raster file to the target grid.
    
    Args:
        src_path: Path to source raster
        dst_path: Path to write aligned raster
        grid_def: Target grid definition from define_target_grid
        resampling: Resampling algorithm (e.g. bilinear for continuous, nearest for categorical)
        nodata_val: Nodata value to use in aligned raster
    """
    try:
        with rasterio.open(src_path) as src:
            profile = src.profile.copy()
            profile.update({
                'crs': grid_def['crs'],
                'transform': grid_def['transform'],
                'width': grid_def['width'],
                'height': grid_def['height'],
                'nodata': nodata_val
            })
            
            with rasterio.open(dst_path, 'w', **profile) as dst:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=rasterio.band(dst, 1),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=grid_def['transform'],
                    dst_crs=grid_def['crs'],
                    resampling=resampling,
                    src_nodata=src.nodata,
                    dst_nodata=nodata_val
                )
        return True
    except Exception as e:
        logger.error(f"Failed to align raster {src_path}: {e}")
        return False

def rasterize_buildings(
    geojson_path: str,
    dst_path: str,
    grid_def: Dict,
    nodata_val: float = -9999.0
) -> bool:
    """Rasterizes building footprint polygons onto the target grid as binary values.
    
    1.0 represents building present, 0.0 represents clear.
    """
    try:
        gdf = gpd.read_file(geojson_path)
        if gdf.empty:
            # Generate empty array
            burned = np.zeros((grid_def['height'], grid_def['width']), dtype=np.float32)
        else:
            gdf = gdf.to_crs(grid_def['crs'])
            geom_value_pairs = [(geom, 1.0) for geom in gdf.geometry if geom is not None and not geom.is_empty]
            
            if not geom_value_pairs:
                burned = np.zeros((grid_def['height'], grid_def['width']), dtype=np.float32)
            else:
                burned = rasterize(
                    geom_value_pairs,
                    out_shape=(grid_def['height'], grid_def['width']),
                    transform=grid_def['transform'],
                    fill=0.0,
                    all_touched=True,
                    dtype=np.float32
                )
        
        # Write to target raster path
        profile = {
            'driver': 'GTiff',
            'dtype': 'float32',
            'nodata': nodata_val,
            'width': grid_def['width'],
            'height': grid_def['height'],
            'count': 1,
            'crs': grid_def['crs'],
            'transform': grid_def['transform']
        }
        
        with rasterio.open(dst_path, 'w', **profile) as dst:
            dst.write(burned, 1)
            
        logger.info(f"Successfully rasterized buildings to {dst_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to rasterize buildings from {geojson_path}: {e}")
        return False

def stack_aligned_layers(
    layers: Dict[str, str],
    dst_path: str,
    grid_def: Dict,
    nodata_val: float = -9999.0
) -> Optional[str]:
    """Stacks individual aligned rasters into a single multi-band raster.
    
    Bands:
        1: LST
        2: NDVI
        3: NDBI
        4: LULC
        5: Air Temp
        6: Humidity
        7: Wind Speed
        8: GHSL built-up fraction
        9: OSM building footprint
    """
    band_order = [
        'lst', 'ndvi', 'ndbi', 'lulc', 'air_temp',
        'humidity', 'wind_speed', 'ghsl', 'buildings'
    ]
    
    try:
        profile = {
            'driver': 'GTiff',
            'dtype': 'float32',
            'nodata': nodata_val,
            'width': grid_def['width'],
            'height': grid_def['height'],
            'count': len(band_order),
            'crs': grid_def['crs'],
            'transform': grid_def['transform']
        }
        
        with rasterio.open(dst_path, 'w', **profile) as dst:
            for idx, name in enumerate(band_order, start=1):
                if name not in layers or not os.path.exists(layers[name]):
                    # Write empty/nodata band if layer is missing
                    logger.warning(f"Layer {name} is missing, writing nodata to band {idx}.")
                    data = np.full((grid_def['height'], grid_def['width']), nodata_val, dtype=np.float32)
                else:
                    with rasterio.open(layers[name]) as src:
                        data = src.read(1)
                
                # Write to corresponding band index
                dst.write(data.astype(np.float32), idx)
                # Set band descriptions
                dst.set_band_description(idx, name)
                
        logger.info(f"Successfully created aligned raster stack at {dst_path}")
        return dst_path
    except Exception as e:
        logger.error(f"Failed to create raster stack: {e}")
        return None
