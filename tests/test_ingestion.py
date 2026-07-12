import os
import zipfile
import io
import json
import pytest

# Skip module if dependencies are missing (e.g. in basic CI collect-only environment)
np = pytest.importorskip("numpy")
rasterio = pytest.importorskip("rasterio")
ee = pytest.importorskip("ee")
gpd = pytest.importorskip("geopandas")

from unittest.mock import patch, MagicMock
import numpy as np
import rasterio
from rasterio.transform import from_origin

from ingestion.landsat import fetch_landsat_lst
from ingestion.sentinel import fetch_sentinel_data
from ingestion.era5 import fetch_era5_data
from ingestion.osm_ghsl import fetch_ghsl_built_density, fetch_osm_buildings

def create_dummy_tif_in_memory() -> bytes:
    """Generates a small in-memory GeoTIFF file and returns its bytes."""
    buf = io.BytesIO()
    transform = from_origin(76.5, 29.5, 0.05, 0.05)
    with rasterio.open(
        buf,
        'w',
        driver='GTiff',
        height=5,
        width=5,
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=transform,
        nodata=-9999.0
    ) as dst:
        dst.write(np.ones((5, 5), dtype=np.float32), 1)
    return buf.getvalue()

def create_dummy_zip_bytes() -> bytes:
    """Generates an in-memory ZIP archive containing a dummy GeoTIFF."""
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w') as zf:
        zf.writestr("extracted_image.tif", create_dummy_tif_in_memory())
    return zip_buf.getvalue()

@pytest.fixture
def mock_ee():
    """Mocks Google Earth Engine library and its components."""
    # 1. Patch the authentication checks in all target modules
    with patch('ingestion.landsat.authenticate_and_initialize_gee', return_value=True), \
         patch('ingestion.sentinel.authenticate_and_initialize_gee', return_value=True), \
         patch('ingestion.era5.authenticate_and_initialize_gee', return_value=True), \
         patch('ingestion.osm_ghsl.authenticate_and_initialize_gee', return_value=True), \
         patch('ee.Initialize') as mock_init, \
         patch('ee.ServiceAccountCredentials') as mock_creds, \
         patch('ee.Geometry.BBox') as mock_bbox, \
         patch('ee.ImageCollection') as mock_coll, \
         patch('ee.Image') as mock_img:
        
        # Setup mock return objects for GEE chaining
        mock_bbox_inst = MagicMock()
        mock_bbox.return_value = mock_bbox_inst
        
        mock_coll_inst = MagicMock()
        mock_coll.return_value = mock_coll_inst
        mock_coll_inst.filterBounds.return_value = mock_coll_inst
        mock_coll_inst.filterDate.return_value = mock_coll_inst
        mock_coll_inst.map.return_value = mock_coll_inst
        mock_coll_inst.select.return_value = mock_coll_inst
        
        mock_image_inst = MagicMock()
        mock_coll_inst.median.return_value = mock_image_inst
        mock_coll_inst.mean.return_value = mock_image_inst
        mock_coll_inst.mode.return_value = mock_image_inst
        
        mock_image_inst.clip.return_value = mock_image_inst
        mock_image_inst.select.return_value = mock_image_inst
        mock_image_inst.getDownloadURL.return_value = "http://mock-gee-download-url.com/archive.zip"
        
        # Support operations on Image elements
        mock_image_inst.multiply.return_value = mock_image_inst
        mock_image_inst.subtract.return_value = mock_image_inst
        mock_image_inst.add.return_value = mock_image_inst
        mock_image_inst.addBands.return_value = mock_image_inst
        mock_image_inst.rename.return_value = mock_image_inst
        
        yield {
            'bbox': mock_bbox_inst,
            'collection': mock_coll_inst,
            'image': mock_image_inst
        }

@pytest.fixture
def mock_requests_zip():
    """Mocks requests.get to return a ZIP file containing a dummy GeoTIFF."""
    with patch('requests.get') as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = create_dummy_zip_bytes()
        mock_get.return_value = mock_resp
        yield mock_get

def test_fetch_landsat_lst(mock_ee, mock_requests_zip, tmp_path):
    """Verify Landsat LST fetcher processes collections and saves output."""
    output_dir = str(tmp_path / "raw")
    bbox = [76.5, 27.0, 78.5, 29.5]
    
    path = fetch_landsat_lst(bbox, "2023-06-01", "2023-06-15", output_dir)
    
    assert path is not None
    assert os.path.exists(path)
    assert path.endswith("landsat_lst.tif")
    
    # Read output and verify it's a valid raster
    with rasterio.open(path) as src:
        assert src.count == 1
        assert src.shape == (5, 5)

def test_fetch_sentinel_data(mock_ee, mock_requests_zip, tmp_path):
    """Verify Sentinel-2/Dynamic World fetcher downloads NDVI, NDBI, and LULC."""
    output_dir = str(tmp_path / "raw")
    bbox = [76.5, 27.0, 78.5, 29.5]
    
    results = fetch_sentinel_data(bbox, "2023-06-01", "2023-06-15", output_dir)
    
    assert 'ndvi' in results
    assert 'ndbi' in results
    assert 'lulc' in results
    assert os.path.exists(results['ndvi'])
    assert os.path.exists(results['ndbi'])
    assert os.path.exists(results['lulc'])

def test_fetch_era5_data(mock_ee, mock_requests_zip, tmp_path):
    """Verify ERA5 fetcher downloads temp, humidity, and wind speed."""
    output_dir = str(tmp_path / "raw")
    bbox = [76.5, 27.0, 78.5, 29.5]
    
    results = fetch_era5_data(bbox, "2023-06-01", "2023-06-15", output_dir)
    
    assert 'air_temp' in results
    assert 'humidity' in results
    assert 'wind_speed' in results
    assert os.path.exists(results['air_temp'])

def test_fetch_ghsl_built_density(mock_ee, mock_requests_zip, tmp_path):
    """Verify GHSL built density downloads successfully."""
    output_dir = str(tmp_path / "raw")
    bbox = [76.5, 27.0, 78.5, 29.5]
    
    path = fetch_ghsl_built_density(bbox, output_dir)
    assert path is not None
    assert os.path.exists(path)

def test_fetch_osm_buildings(tmp_path):
    """Verify OSM building loader parses Overpass API and saves GeoJSON."""
    output_dir = str(tmp_path / "raw")
    bbox = [76.5, 27.0, 78.5, 29.5]
    
    mock_overpass_response = {
        "elements": [
            {
                "type": "way",
                "id": 12345,
                "geometry": [
                    {"lat": 27.1, "lon": 76.6},
                    {"lat": 27.2, "lon": 76.6},
                    {"lat": 27.2, "lon": 76.7},
                    {"lat": 27.1, "lon": 76.7},
                    {"lat": 27.1, "lon": 76.6}
                ],
                "tags": {"building": "yes"}
            }
        ]
    }
    
    with patch('requests.post') as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_overpass_response
        mock_post.return_value = mock_resp
        
        path = fetch_osm_buildings(bbox, output_dir)
        
        assert path is not None
        assert os.path.exists(path)
        
        with open(path, "r") as f:
            data = json.load(f)
            assert data["type"] == "FeatureCollection"
            assert len(data["features"]) == 1
            assert data["features"][0]["geometry"]["type"] == "Polygon"
            assert data["features"][0]["properties"]["building"] == "yes"
