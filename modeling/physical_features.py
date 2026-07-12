import numpy as np
import logging
from typing import Dict, Union

logger = logging.getLogger(__name__)

def compute_albedo_proxy(
    ndvi: Union[np.ndarray, float],
    ndbi: Union[np.ndarray, float]
) -> Union[np.ndarray, float]:
    """Derives a surface albedo proxy based on vegetation and built-up indices.
    
    Formula: albedo = 0.3 * (1.0 - NDVI) + 0.1 * NDBI + 0.1
    Clamped to physical range [0.0, 0.9].
    """
    albedo = 0.3 * (1.0 - ndvi) + 0.1 * ndbi + 0.1
    if isinstance(albedo, np.ndarray):
        return np.clip(albedo, 0.0, 0.9)
    return min(max(albedo, 0.0), 0.9)

def compute_emissivity_proxy(
    ndvi: Union[np.ndarray, float],
    ndvi_min: float = 0.2,
    ndvi_max: float = 0.5
) -> Union[np.ndarray, float]:
    """Derives surface emissivity (epsilon) using the Sobrino et al. empirical method.
    
    Formula:
        If NDVI < ndvi_min (bare soil/water/urban): emissivity = 0.97
        If NDVI > ndvi_max (full vegetation): emissivity = 0.99
        Otherwise: emissivity = 0.004 * Pv + 0.986
        where Pv (Fraction of Vegetation) = ((NDVI - ndvi_min) / (ndvi_max - ndvi_min)) ** 2
    """
    if isinstance(ndvi, np.ndarray):
        # Vectorized version
        pv = np.square((ndvi - ndvi_min) / (ndvi_max - ndvi_min))
        pv = np.clip(pv, 0.0, 1.0)
        emissivity = 0.004 * pv + 0.986
        
        # Apply thresholds
        emissivity[ndvi < ndvi_min] = 0.97
        emissivity[ndvi > ndvi_max] = 0.99
        return emissivity
    else:
        # Scalar version
        if ndvi < ndvi_min:
            return 0.97
        elif ndvi > ndvi_max:
            return 0.99
        else:
            pv = ((ndvi - ndvi_min) / (ndvi_max - ndvi_min)) ** 2
            return 0.004 * pv + 0.986

def compute_sky_view_factor_proxy(
    building_density: Union[np.ndarray, float]
) -> Union[np.ndarray, float]:
    """Derives sky view factor (SVF) proxy based on building density.
    
    Formula: SVF = 1.0 - 0.7 * building_density
    Clamped to range [0.1, 1.0] representing canyon confinement.
    """
    svf = 1.0 - 0.7 * building_density
    if isinstance(svf, np.ndarray):
        return np.clip(svf, 0.1, 1.0)
    return min(max(svf, 0.1), 1.0)

def compute_evapotranspiration_proxy(
    ndvi: Union[np.ndarray, float],
    humidity: Union[np.ndarray, float]
) -> Union[np.ndarray, float]:
    """Derives a basic evapotranspiration (ET) proxy based on vegetation and relative humidity.
    
    Higher vegetation and lower relative humidity (higher vapor pressure deficit) increase ET.
    Formula: ET_proxy = NDVI * (1.0 - humidity / 100.0)
    Clamped to [0.0, 1.0].
    """
    et = ndvi * (1.0 - humidity / 100.0)
    if isinstance(et, np.ndarray):
        return np.clip(et, 0.0, 1.0)
    return min(max(et, 0.0), 1.0)

def extract_physical_features(stack_data: np.ndarray, band_names: list) -> Dict[str, np.ndarray]:
    """Extracts all physical features from a loaded multi-band raster stack.
    
    Bands expected in stack: 'ndvi', 'ndbi', 'humidity', 'buildings' (or equivalents)
    """
    # Create band index map
    idx_map = {name: i for i, name in enumerate(band_names)}
    
    # Required keys for derivation
    ndvi = stack_data[idx_map['ndvi']]
    ndbi = stack_data[idx_map['ndbi']]
    humidity = stack_data[idx_map['humidity']]
    buildings = stack_data[idx_map['buildings']]
    
    albedo = compute_albedo_proxy(ndvi, ndbi)
    emissivity = compute_emissivity_proxy(ndvi)
    svf = compute_sky_view_factor_proxy(buildings)
    et = compute_evapotranspiration_proxy(ndvi, humidity)
    
    return {
        'albedo': albedo,
        'emissivity': emissivity,
        'svf': svf,
        'et': et
    }
