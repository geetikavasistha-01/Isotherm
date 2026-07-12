import os
import json
import pytest

# Skip module if dependencies are missing (e.g. in basic CI collect-only environment)
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
rasterio = pytest.importorskip("rasterio")
xgboost = pytest.importorskip("xgboost")
shap = pytest.importorskip("shap")

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from driver_analysis.attributions import (
    load_aligned_stack,
    preprocess_data,
    train_xgboost,
    explain_drivers,
    save_attribution_rasters
)

def create_synthetic_stack(path: str, height: int = 15, width: int = 15):
    """Creates a synthetic multi-band stack representing aligned layers with physical rules.
    
    Bands:
        1: lst
        2: ndvi
        3: ndbi
        4: lulc
        5: air_temp
        6: humidity
        7: wind_speed
        8: ghsl
        9: buildings
    """
    transform = from_origin(76.5, 29.5, 0.01, 0.01)
    
    # Generate features
    np.random.seed(42)
    ndvi = np.random.uniform(0.1, 0.8, (height, width))
    ndbi = np.random.uniform(-0.5, 0.5, (height, width))
    lulc = np.random.choice([0, 1, 6], size=(height, width)).astype(float) # 0: water, 1: forest, 6: built
    air_temp = np.random.uniform(28.0, 35.0, (height, width))
    humidity = np.random.uniform(40.0, 70.0, (height, width))
    wind_speed = np.random.uniform(1.0, 5.0, (height, width))
    ghsl = np.random.uniform(0.0, 1.0, (height, width))
    buildings = np.random.choice([0.0, 1.0], size=(height, width)).astype(float)
    
    # LST generated with physical rules:
    # LST = Base + 1.1 * air_temp - 8.0 * ndvi + 5.0 * ndbi + 4.0 * buildings + noise
    # (High vegetation cools LST; built elements/impervious layers heat LST)
    noise = np.random.normal(0, 0.2, (height, width))
    lst = 15.0 + 1.1 * air_temp - 8.0 * ndvi + 5.0 * ndbi + 4.0 * buildings + noise
    
    # Bundle together
    stack = np.stack([
        lst, ndvi, ndbi, lulc, air_temp,
        humidity, wind_speed, ghsl, buildings
    ]).astype(np.float32)
    
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=9,
        dtype='float32',
        crs='EPSG:4326',
        transform=transform,
        nodata=-9999.0
    ) as dst:
        for idx in range(1, 10):
            dst.write(stack[idx - 1], idx)
            # Set band descriptions
            band_names = ['lst', 'ndvi', 'ndbi', 'lulc', 'air_temp', 'humidity', 'wind_speed', 'ghsl', 'buildings']
            dst.set_band_description(idx, band_names[idx - 1])

def test_driver_analysis_pipeline(tmp_path):
    """Verify loading, preprocessing, model fitting, and SHAP calculation."""
    stack_path = os.path.join(tmp_path, "synthetic_stack.tif")
    output_dir = os.path.join(tmp_path, "output")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Create synthetic data
    create_synthetic_stack(stack_path, height=20, width=20)
    assert os.path.exists(stack_path)
    
    # 2. Load aligned stack
    data, meta = load_aligned_stack(stack_path)
    assert data.shape == (9, 20, 20)
    assert meta['descriptions'] == ['lst', 'ndvi', 'ndbi', 'lulc', 'air_temp', 'humidity', 'wind_speed', 'ghsl', 'buildings']
    
    # 3. Preprocess
    X, y, valid_mask, h, w = preprocess_data(data, meta['descriptions'])
    assert h == 20
    assert w == 20
    assert len(X) == 400
    assert 'ndvi' in X.columns
    assert 'ndbi' in X.columns
    # Verify dummy variables are present
    assert 'lulc_0' in X.columns
    assert 'lulc_6' in X.columns
    
    # 4. Train model
    model = train_xgboost(X, y, subsample_limit=None)
    # Check if XGBoost score is high on synthetic linear-ish data
    r2 = model.score(X, y)
    assert r2 > 0.85
    
    # 5. Explain drivers (SHAP)
    # Since the sample is small (400), we explain all pixels
    shap_vals, global_rank, zonal_rank = explain_drivers(model, X, sample_size=500)
    
    assert shap_vals.shape == (400, len(X.columns))
    
    # Verify physical relationships in SHAP attributions:
    # 1. NDVI should have a negative relationship (higher NDVI -> lower LST -> negative SHAP contribution)
    # We look at correlation between feature value and SHAP value.
    ndvi_values = X['ndvi'].values
    ndvi_shaps = shap_vals[:, X.columns.get_loc('ndvi')]
    ndvi_corr = np.corrcoef(ndvi_values, ndvi_shaps)[0, 1]
    # Correlation between NDVI and its SHAP contribution to temperature should be negative
    assert ndvi_corr < -0.5
    
    # 2. Buildings should have a positive relationship (higher building density -> higher LST -> positive SHAP)
    buildings_values = X['buildings'].values
    buildings_shaps = shap_vals[:, X.columns.get_loc('buildings')]
    # Check mean SHAP where buildings exist (should be positive/warming)
    mean_building_shap_present = np.mean(buildings_shaps[buildings_values == 1.0])
    mean_building_shap_absent = np.mean(buildings_shaps[buildings_values == 0.0])
    assert mean_building_shap_present > mean_building_shap_absent
    
    # 6. Save attributions GeoTIFF
    output_raster = os.path.join(output_dir, "shap_attributions.tif")
    save_attribution_rasters(
        shap_values=shap_vals,
        valid_mask=valid_mask,
        height=h,
        width=w,
        feature_names=list(X.columns),
        meta=meta,
        output_path=output_raster
    )
    assert os.path.exists(output_raster)
    
    with rasterio.open(output_raster) as src:
        assert src.count == len(X.columns)
        assert src.shape == (20, 20)
        assert src.descriptions[0] == "shap_ndvi"
