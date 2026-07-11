import argparse
import logging
import os
import sys
from typing import Dict

# Add workspace root to PYTHONPATH so we can import from config, ingestion, etc.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings
from ingestion.landsat import fetch_landsat_lst
from ingestion.sentinel import fetch_sentinel_data
from ingestion.era5 import fetch_era5_data
from ingestion.osm_ghsl import fetch_ghsl_built_density, fetch_osm_buildings
from processing.alignment import (
    define_target_grid,
    align_raster,
    rasterize_buildings,
    stack_aligned_layers
)
from rasterio.warp import Resampling

# Configure Logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("run_ingestion")

def main():
    parser = argparse.ArgumentParser(description="Urban Heat AI Data Ingestion and Preprocessing Pipeline")
    parser.add_argument("--start-date", type=str, help="Start date (YYYY-MM-DD), overrides env/default")
    parser.add_argument("--end-date", type=str, help="End date (YYYY-MM-DD), overrides env/default")
    parser.add_argument("--bbox", type=str, help="Bounding box as '[min_lon, min_lat, max_lon, max_lat]'")
    parser.add_argument("--output-dir", type=str, default=settings.DATA_DIR, help="Output directory for rasters")
    parser.add_argument("--dry-run", action="store_true", help="Perform config validation and exits without calling live APIs")
    
    args = parser.parse_args()
    
    # 1. Resolve configuration parameters
    start_date = args.start_date or settings.START_DATE
    end_date = args.end_date or settings.END_DATE
    
    if args.bbox:
        import json
        try:
            bbox = json.loads(args.bbox)
        except json.JSONDecodeError:
            bbox = [float(x.strip()) for x in args.bbox.strip("[]()").split(",")]
    else:
        bbox = settings.STUDY_REGION_BBOX
        
    # Validate resolved parameters via Settings model
    try:
        from pydantic import ValidationError
        from config.settings import Settings
        # Test validation locally by instantiating Settings with overrides
        temp_settings = Settings(
            START_DATE=start_date,
            END_DATE=end_date,
            STUDY_REGION_BBOX=bbox,
            DATA_DIR=args.output_dir
        )
        logger.info("Configuration parameters validated successfully.")
    except ValidationError as e:
        logger.error(f"Invalid configuration parameters: {e}")
        sys.exit(1)

    logger.info(f"Pipeline Config: Start Date = {start_date}, End Date = {end_date}")
    logger.info(f"Pipeline Config: Bounding Box = {bbox}")
    logger.info(f"Pipeline Config: Output Directory = {args.output_dir}")

    if args.dry_run:
        logger.info("Dry run requested. Configuration is valid. Exiting successfully.")
        sys.exit(0)

    # Paths for intermediate data download
    raw_dir = os.path.join(args.output_dir, "raw")
    aligned_dir = os.path.join(args.output_dir, "aligned")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(aligned_dir, exist_ok=True)

    # 2. Ingest Data Sources
    # Landsat 8 LST
    landsat_raw = fetch_landsat_lst(bbox, start_date, end_date, raw_dir)
    if not landsat_raw:
        logger.error("Landsat LST download failed. Aborting ingestion pipeline.")
        sys.exit(1)

    # Sentinel-2 & Dynamic World LULC
    s2_raw = fetch_sentinel_data(bbox, start_date, end_date, raw_dir)
    if not s2_raw or 'ndvi' not in s2_raw or 'ndbi' not in s2_raw or 'lulc' not in s2_raw:
        logger.error("Sentinel-2 / Dynamic World download failed. Aborting.")
        sys.exit(1)

    # ERA5 weather
    era5_raw = fetch_era5_data(bbox, start_date, end_date, raw_dir)
    if not era5_raw or 'air_temp' not in era5_raw or 'humidity' not in era5_raw or 'wind_speed' not in era5_raw:
        logger.error("ERA5 meteorological data download failed. Aborting.")
        sys.exit(1)

    # GHSL built density
    ghsl_raw = fetch_ghsl_built_density(bbox, raw_dir)
    if not ghsl_raw:
        logger.error("GHSL density download failed. Aborting.")
        sys.exit(1)

    # OSM Buildings
    osm_raw = fetch_osm_buildings(bbox, raw_dir)
    if not osm_raw:
        logger.error("OSM building footprints download failed. Aborting.")
        sys.exit(1)

    # 3. Perform Alignment & Reprojection
    logger.info("Defining target alignment grid...")
    grid_def = define_target_grid(bbox, resolution=30.0, target_crs="EPSG:32643")
    logger.info(f"Target grid dimensions: {grid_def['width']}x{grid_def['height']} pixels.")

    # Paths for aligned outputs
    aligned_paths = {
        'lst': os.path.join(aligned_dir, "aligned_lst.tif"),
        'ndvi': os.path.join(aligned_dir, "aligned_ndvi.tif"),
        'ndbi': os.path.join(aligned_dir, "aligned_ndbi.tif"),
        'lulc': os.path.join(aligned_dir, "aligned_lulc.tif"),
        'air_temp': os.path.join(aligned_dir, "aligned_air_temp.tif"),
        'humidity': os.path.join(aligned_dir, "aligned_humidity.tif"),
        'wind_speed': os.path.join(aligned_dir, "aligned_wind_speed.tif"),
        'ghsl': os.path.join(aligned_dir, "aligned_ghsl.tif"),
        'buildings': os.path.join(aligned_dir, "aligned_buildings.tif")
    }

    # Align individual rasters
    align_raster(landsat_raw, aligned_paths['lst'], grid_def, Resampling.bilinear)
    align_raster(s2_raw['ndvi'], aligned_paths['ndvi'], grid_def, Resampling.bilinear)
    align_raster(s2_raw['ndbi'], aligned_paths['ndbi'], grid_def, Resampling.bilinear)
    align_raster(s2_raw['lulc'], aligned_paths['lulc'], grid_def, Resampling.nearest)
    align_raster(era5_raw['air_temp'], aligned_paths['air_temp'], grid_def, Resampling.bilinear)
    align_raster(era5_raw['humidity'], aligned_paths['humidity'], grid_def, Resampling.bilinear)
    align_raster(era5_raw['wind_speed'], aligned_paths['wind_speed'], grid_def, Resampling.bilinear)
    align_raster(ghsl_raw, aligned_paths['ghsl'], grid_def, Resampling.bilinear)

    # Rasterize vector OSM building footprints
    rasterize_buildings(osm_raw, aligned_paths['buildings'], grid_def)

    # 4. Multi-band Stack
    stack_output_path = os.path.join(args.output_dir, "aligned_stack.tif")
    stack_path = stack_aligned_layers(aligned_paths, stack_output_path, grid_def)

    if stack_path and os.path.exists(stack_path):
        logger.info(f"Pipeline completed successfully. Multi-band stack created at {stack_path}")
    else:
        logger.error("Pipeline failed to create final multi-band stack.")
        sys.exit(1)

if __name__ == "__main__":
    main()
