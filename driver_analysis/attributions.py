import os
import logging
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine
import xgboost as xgb
import shap
from typing import Dict, List, Tuple, Any, Optional

logger = logging.getLogger(__name__)

# Expected band names in the input aligned stack
BAND_NAMES = [
    'lst', 'ndvi', 'ndbi', 'lulc', 'air_temp',
    'humidity', 'wind_speed', 'ghsl', 'buildings'
]

# Mapping of Dynamic World LULC labels (0-8) to human-readable names
LULC_NAMES = {
    0: 'water',
    1: 'trees',
    2: 'grass',
    3: 'flooded_vegetation',
    4: 'crops',
    5: 'shrub_and_scrub',
    6: 'built',
    7: 'bare',
    8: 'snow_and_ice'
}

def load_aligned_stack(stack_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Loads the aligned multi-band GeoTIFF stack.
    
    Returns:
        tuple: (data array of shape [bands, height, width], metadata dictionary)
    """
    logger.info(f"Loading aligned raster stack from {stack_path}...")
    if not os.path.exists(stack_path):
        raise FileNotFoundError(f"Input stack not found: {stack_path}")
        
    with rasterio.open(stack_path) as src:
        data = src.read()
        meta = src.meta.copy()
        # Verify descriptions if present
        descriptions = list(src.descriptions)
        meta['descriptions'] = descriptions if any(descriptions) else BAND_NAMES
        
    logger.info(f"Loaded stack with shape {data.shape} and CRS {meta['crs']}.")
    return data, meta

def preprocess_data(
    data: np.ndarray,
    band_names: List[str],
    nodata_val: float = -9999.0
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray, int, int]:
    """Preprocesses spatial bands into tabular format.
    
    1. Removes pixels where target 'lst' or any feature is nodata.
    2. One-hot encodes the categorical 'lulc' band.
    3. Separates features and target.
    
    Returns:
        tuple: (features DataFrame, target Series, valid_mask 2D array, height, width)
    """
    logger.info("Preprocessing raster data for ML training...")
    bands, height, width = data.shape
    
    # 1. Create a mask of valid pixels (no nodata in any band)
    valid_mask = np.all(data != nodata_val, axis=0)
    
    n_valid = np.sum(valid_mask)
    logger.info(f"Total pixels: {height * width}, Valid non-nodata pixels: {n_valid} ({n_valid/(height*width)*100:.2f}%)")
    
    if n_valid == 0:
        raise ValueError("No valid non-nodata pixels found in the input raster stack.")

    # 2. Extract and flatten valid pixels
    flat_data = {}
    for i, name in enumerate(band_names):
        flat_data[name] = data[i][valid_mask]
        
    df = pd.DataFrame(flat_data)
    
    # Target variable
    y = df['lst']
    
    # Features (excluding target LST)
    X = df.drop(columns=['lst'])
    
    # 3. One-hot encode 'lulc' (categories 0 to 8)
    # Ensure all possible classes (0-8) are represented, even if absent in data
    X['lulc'] = X['lulc'].astype(int)
    lulc_dummies = pd.get_dummies(X['lulc'], prefix='lulc')
    
    # Reindex columns to guarantee lulc_0 to lulc_8 are present
    expected_lulc_cols = [f"lulc_{i}" for i in range(9)]
    lulc_dummies = lulc_dummies.reindex(columns=expected_lulc_cols, fill_value=0)
    
    # Concatenate dummy columns and drop original categorical column
    X = pd.concat([X.drop(columns=['lulc']), lulc_dummies], axis=1)
    
    # Standardize column types to float32
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    
    return X, y, valid_mask, height, width

def train_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    subsample_limit: Optional[int] = 50000
) -> xgb.XGBRegressor:
    """Trains an XGBoost regressor model on tabular features to predict LST.
    
    Sub-samples pixels if they exceed subsample_limit to manage memory/speed.
    """
    logger.info("Training XGBoost Regressor model...")
    
    X_train, y_train = X, y
    if subsample_limit and len(X) > subsample_limit:
        logger.info(f"Subsampling {subsample_limit} pixels for model training...")
        idx = np.random.choice(len(X), size=subsample_limit, replace=False)
        X_train = X.iloc[idx]
        y_train = y.iloc[idx]
        
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Report training score
    r2 = model.score(X_train, y_train)
    logger.info(f"Model trained successfully. R² on training sample: {r2:.4f}")
    return model

def explain_drivers(
    model: xgb.XGBRegressor,
    X: pd.DataFrame,
    sample_size: int = 10000
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Computes SHAP attribution values and aggregates global & zonal statistics.
    
    Sub-samples pixels for SHAP computation if they exceed sample_size.
    
    Returns:
        tuple: (shap_values array of shape [N, features], global_rankings, zonal_rankings)
    """
    logger.info("Computing SHAP values using TreeExplainer...")
    
    # Create explainer
    explainer = shap.TreeExplainer(model)
    
    # Sample data for SHAP computation (SHAP is expensive on millions of pixels)
    X_sample = X
    if len(X) > sample_size:
        logger.info(f"Subsampling {sample_size} pixels for SHAP calculations...")
        idx = np.random.choice(len(X), size=sample_size, replace=False)
        X_sample = X.iloc[idx]
    else:
        idx = np.arange(len(X))
        
    shap_results = explainer(X_sample)
    # SHAP values shape: [sample_size, features]
    shap_values = shap_results.values
    
    # 1. Global attribution rankings (mean absolute SHAP)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    global_rankings = {
        col: float(val) for col, val in zip(X.columns, mean_abs_shap)
    }
    # Sort descending
    global_rankings = dict(sorted(global_rankings.items(), key=lambda x: x[1], reverse=True))
    
    # 2. Zonal rankings (grouped by LULC class)
    # Reconstruct LULC label for the sampled pixels from the one-hot columns
    lulc_cols = [f"lulc_{i}" for i in range(9)]
    # Argmax on dummy columns to find original label index
    sample_lulc_idx = np.argmax(X_sample[lulc_cols].values, axis=1)
    
    # Average SHAP values per feature per LULC class
    zonal_stats = {}
    for class_id, class_name in LULC_NAMES.items():
        class_mask = (sample_lulc_idx == class_id)
        if np.any(class_mask):
            class_shap = shap_values[class_mask]
            # Mean SHAP value (directional impact: + warming, - cooling)
            mean_shap = np.mean(class_shap, axis=0)
            zonal_stats[class_name] = {
                col: float(val) for col, val in zip(X.columns, mean_shap)
            }
        else:
            zonal_stats[class_name] = {col: 0.0 for col in X.columns}
            
    # For full grid output, we compute SHAP for all pixels if possible,
    # or interpolate. For local files, we compute SHAP in batches to prevent memory overflow.
    logger.info("Computing full-grid SHAP attributions in batches...")
    full_shap = np.zeros((len(X), X.shape[1]), dtype=np.float32)
    batch_size = 50000
    for start in range(0, len(X), batch_size):
        end = min(start + batch_size, len(X))
        full_shap[start:end] = explainer.shap_values(X.iloc[start:end])
        
    return full_shap, global_rankings, zonal_stats

def save_attribution_rasters(
    shap_values: np.ndarray,
    valid_mask: np.ndarray,
    height: int,
    width: int,
    feature_names: List[str],
    meta: Dict[str, Any],
    output_path: str,
    nodata_val: float = -9999.0
) -> str:
    """Reconstructs SHAP attributions spatially and saves them as a multi-band GeoTIFF."""
    logger.info(f"Re-assembling and saving SHAP attribution raster to {output_path}...")
    
    n_features = len(feature_names)
    
    # Prepare output profile
    profile = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'nodata': nodata_val,
        'width': width,
        'height': height,
        'count': n_features,
        'crs': meta['crs'],
        'transform': meta['transform']
    }
    
    with rasterio.open(output_path, 'w', **profile) as dst:
        for idx, feature_name in enumerate(feature_names, start=1):
            # Create a 2D spatial grid initialized to nodata
            grid = np.full((height, width), nodata_val, dtype=np.float32)
            
            # Map valid 1D SHAP values back to their 2D locations
            grid[valid_mask] = shap_values[:, idx - 1]
            
            # Write to GeoTIFF band
            dst.write(grid, idx)
            dst.set_band_description(idx, f"shap_{feature_name}")
            
    logger.info(f"SHAP attribution raster stack saved successfully at {output_path}")
    return output_path
