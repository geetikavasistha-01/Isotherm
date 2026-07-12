import os
import json
import pytest

# Skip module if dependencies are missing (e.g. in basic CI collect-only environment)
np = pytest.importorskip("numpy")
rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
shapely = pytest.importorskip("shapely")

import numpy as np
import rasterio
from rasterio.transform import from_origin
import geopandas as gpd
from shapely.geometry import Polygon

from processing.alignment import (
    define_target_grid,
    align_raster,
    rasterize_buildings,
    stack_aligned_layers
)

def create_dummy_raster(path: str, width: int, height: int, value: float = 1.0):
    """Creates a dummy EPSG:4326 raster file for testing alignment."""
    # Origin near Delhi-NCR
    transform = from_origin(76.0, 30.0, 0.1, 0.1)  # 0.1 degree resolution
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=transform,
        nodata=-9999.0
    ) as dst:
        data = np.full((height, width), value, dtype=np.float32)
        dst.write(data, 1)

def create_dummy_geojson(path: str):
    """Creates a dummy OSM buildings GeoJSON file containing one polygon."""
    # Polygon overlaps with Delhi-NCR UTM zone
    poly = Polygon([
        (77.0, 28.5),
        (77.1, 28.5),
        (77.1, 28.6),
        (77.0, 28.6),
        (77.0, 28.5)
    ])
    
    gdf = gpd.GeoDataFrame(
        {"building": ["yes"]},
        geometry=[poly],
        crs="EPSG:4326"
    )
    gdf.to_file(path, driver="GeoJSON")

def test_define_target_grid():
    """Verify target grid definition calculates correct dimensions and transform."""
    bbox = [76.5, 27.0, 78.5, 29.5]  # Delhi-NCR
    grid_def = define_target_grid(bbox, resolution=30.0, target_crs="EPSG:32643")
    
    assert grid_def["crs"] == "EPSG:32643"
    assert grid_def["width"] > 0
    assert grid_def["height"] > 0
    assert isinstance(grid_def["transform"], rasterio.Affine)

def test_align_raster(tmp_path):
    """Verify reprojection and resampling of a raw raster onto target grid."""
    raw_path = os.path.join(tmp_path, "raw_temp.tif")
    aligned_path = os.path.join(tmp_path, "aligned_temp.tif")
    
    # Create low-res input raster
    create_dummy_raster(raw_path, width=20, height=20, value=42.0)
    
    # Target grid definition (approx. Delhi area, smaller bbox to speed up test)
    bbox = [76.8, 28.2, 77.2, 28.6]
    grid_def = define_target_grid(bbox, resolution=100.0, target_crs="EPSG:32643")
    
    success = align_raster(raw_path, aligned_path, grid_def)
    assert success
    assert os.path.exists(aligned_path)
    
    with rasterio.open(aligned_path) as src:
        assert src.crs.to_string() == "EPSG:32643"
        assert src.shape == (grid_def["height"], grid_def["width"])
        assert src.transform == grid_def["transform"]
        
        # Verify the pixel values are populated (bilinear interpolation near 42.0)
        data = src.read(1)
        assert np.any(data > 0.0)
        assert not np.any(data == -9999.0)

def test_rasterize_buildings(tmp_path):
    """Verify OSM vector polygons are rasterized onto the target grid."""
    geojson_path = os.path.join(tmp_path, "buildings.geojson")
    raster_path = os.path.join(tmp_path, "buildings.tif")
    
    create_dummy_geojson(geojson_path)
    
    bbox = [76.8, 28.2, 77.2, 28.6]
    grid_def = define_target_grid(bbox, resolution=100.0, target_crs="EPSG:32643")
    
    success = rasterize_buildings(geojson_path, raster_path, grid_def)
    assert success
    assert os.path.exists(raster_path)
    
    with rasterio.open(raster_path) as src:
        assert src.shape == (grid_def["height"], grid_def["width"])
        data = src.read(1)
        # Check that we have 1.0 values where buildings exist, and 0.0 elsewhere
        assert np.any(data == 1.0)
        assert np.any(data == 0.0)

def test_stack_aligned_layers(tmp_path):
    """Verify multi-band stack creation and band naming properties."""
    grid_def = define_target_grid([76.8, 28.2, 77.2, 28.6], resolution=100.0, target_crs="EPSG:32643")
    
    # Create mock aligned files
    layers = {}
    band_names = [
        'lst', 'ndvi', 'ndbi', 'lulc', 'air_temp',
        'humidity', 'wind_speed', 'ghsl', 'buildings'
    ]
    
    for idx, name in enumerate(band_names, start=1):
        path = os.path.join(tmp_path, f"aligned_{name}.tif")
        # Write flat value representing the band index
        with rasterio.open(
            path, 'w',
            driver='GTiff',
            width=grid_def['width'],
            height=grid_def['height'],
            count=1,
            dtype='float32',
            crs=grid_def['crs'],
            transform=grid_def['transform'],
            nodata=-9999.0
        ) as dst:
            dst.write(np.full((grid_def['height'], grid_def['width']), float(idx), dtype=np.float32), 1)
        layers[name] = path
        
    stack_output = os.path.join(tmp_path, "stack.tif")
    stack_path = stack_aligned_layers(layers, stack_output, grid_def)
    
    assert stack_path is not None
    assert os.path.exists(stack_path)
    
    with rasterio.open(stack_path) as src:
        assert src.count == 9
        assert src.shape == (grid_def["height"], grid_def["width"])
        # Verify layer descriptions
        assert list(src.descriptions) == band_names
        
        # Verify band values
        for idx in range(1, 10):
            data = src.read(idx)
            assert np.all(data == float(idx))
