import os
import uuid
import json
import logging
from typing import Dict, Any, List
from fastapi import FastAPI, BackgroundTasks, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import rasterio
from shapely.geometry import box
import geopandas as gpd
from rasterio.features import geometry_mask

from api.schemas import IngestRequest, AnalyzeRequest, SimulateRequest, OptimizeRequest, TaskResponse
from api.tasks_store import tasks_store
from config import settings
from simulation.simulator import ScenarioSimulator
from simulation.optimizer import optimize_intervention_placement

# Configure Logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("api_backend")

app = FastAPI(
    title="Urban Heat Mitigation AI/ML API",
    description="Backend API for data acquisition, attribution, scenario simulation, and optimization.",
    version="1.0.0"
)

# Configure CORS for cross-origin frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper function to generate masks from coordinate bounding boxes
def create_mask_from_bbox(stack_path: str, bbox: List[float]) -> np.ndarray:
    if not os.path.exists(stack_path):
        raise FileNotFoundError(f"Aligned stack raster not found at: {stack_path}")
        
    with rasterio.open(stack_path) as src:
        geom = box(bbox[0], bbox[1], bbox[2], bbox[3])
        gdf = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[geom])
        gdf = gdf.to_crs(src.crs)
        
        # geometry_mask yields True for pixels outside geometry by default. 
        # Invert (using ~) so that pixels inside the geometry are True.
        mask = ~geometry_mask(
            [gdf.geometry[0]],
            out_shape=src.shape,
            transform=src.transform,
            invert=False
        )
        return mask

# Background Task Workers
def run_ingestion_task(task_id: str, start_date: str, end_date: str, bbox: List[float], output_dir: str):
    logger.info(f"Task {task_id}: Starting data ingestion...")
    tasks_store.update_task(task_id, "running")
    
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
    
    try:
        raw_dir = os.path.join(output_dir, "raw")
        aligned_dir = os.path.join(output_dir, "aligned")
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(aligned_dir, exist_ok=True)
        
        # 1. Fetch data
        landsat_raw = fetch_landsat_lst(bbox, start_date, end_date, raw_dir)
        if not landsat_raw:
            raise RuntimeError("Landsat LST download failed.")
            
        s2_raw = fetch_sentinel_data(bbox, start_date, end_date, raw_dir)
        if not s2_raw or 'ndvi' not in s2_raw or 'ndbi' not in s2_raw or 'lulc' not in s2_raw:
            raise RuntimeError("Sentinel-2 / Dynamic World download failed.")
            
        era5_raw = fetch_era5_data(bbox, start_date, end_date, raw_dir)
        if not era5_raw:
            raise RuntimeError("ERA5 meteorological data download failed.")
            
        ghsl_raw = fetch_ghsl_built_density(bbox, raw_dir)
        if not ghsl_raw:
            raise RuntimeError("GHSL built-up density download failed.")
            
        osm_raw = fetch_osm_buildings(bbox, raw_dir)
        if not osm_raw:
            raise RuntimeError("OSM building footprints download failed.")
            
        # 2. Resample and Align
        grid_def = define_target_grid(bbox, resolution=30.0, target_crs="EPSG:32643")
        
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
        
        align_raster(landsat_raw, aligned_paths['lst'], grid_def, Resampling.bilinear)
        align_raster(s2_raw['ndvi'], aligned_paths['ndvi'], grid_def, Resampling.bilinear)
        align_raster(s2_raw['ndbi'], aligned_paths['ndbi'], grid_def, Resampling.bilinear)
        align_raster(s2_raw['lulc'], aligned_paths['lulc'], grid_def, Resampling.nearest)
        align_raster(era5_raw['air_temp'], aligned_paths['air_temp'], grid_def, Resampling.bilinear)
        align_raster(era5_raw['humidity'], aligned_paths['humidity'], grid_def, Resampling.bilinear)
        align_raster(era5_raw['wind_speed'], aligned_paths['wind_speed'], grid_def, Resampling.bilinear)
        align_raster(ghsl_raw, aligned_paths['ghsl'], grid_def, Resampling.bilinear)
        
        rasterize_buildings(osm_raw, aligned_paths['buildings'], grid_def)
        
        # 3. Stack aligned layers
        stack_output_path = os.path.join(output_dir, "aligned_stack.tif")
        stack_path = stack_aligned_layers(aligned_paths, stack_output_path, grid_def)
        
        tasks_store.update_task(
            task_id,
            "completed",
            result={"stack_path": stack_path}
        )
        logger.info(f"Task {task_id} completed successfully.")
    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}", exc_info=True)
        tasks_store.update_task(task_id, "failed", error=str(e))

def run_analysis_task(task_id: str, input_stack: str, output_dir: str):
    logger.info(f"Task {task_id}: Starting driver analysis...")
    tasks_store.update_task(task_id, "running")
    
    from driver_analysis.attributions import (
        load_aligned_stack,
        preprocess_data,
        train_xgboost,
        explain_drivers,
        save_attribution_rasters
    )
    
    try:
        if not os.path.exists(input_stack):
            raise FileNotFoundError(f"Input stack file not found: {input_stack}")
            
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Load data
        stack_data, meta = load_aligned_stack(input_stack)
        band_names = meta.get('descriptions', [])
        
        # 2. Fit XGBoost
        X, y, valid_mask, height, width = preprocess_data(stack_data, band_names)
        model = train_xgboost(X, y)
        
        # 3. Compute SHAP attributions
        shap_values, global_rankings, zonal_rankings = explain_drivers(model, X)
        
        # 4. Save rankings
        global_json_path = os.path.join(output_dir, "driver_rankings_global.json")
        zonal_json_path = os.path.join(output_dir, "driver_rankings_zonal.json")
        
        with open(global_json_path, "w") as f:
            json.dump(global_rankings, f, indent=4)
            
        with open(zonal_json_path, "w") as f:
            json.dump(zonal_rankings, f, indent=4)
            
        # 5. Export GeoTIFF SHAP values
        feature_names = list(X.columns)
        output_raster_path = os.path.join(output_dir, "shap_attributions.tif")
        save_attribution_rasters(
            shap_values=shap_values,
            valid_mask=valid_mask,
            height=height,
            width=width,
            feature_names=feature_names,
            meta=meta,
            output_path=output_raster_path
        )
        
        tasks_store.update_task(
            task_id,
            "completed",
            result={
                "global_rankings": global_rankings,
                "zonal_rankings": zonal_rankings,
                "shap_raster_path": output_raster_path
            }
        )
        logger.info(f"Task {task_id} completed successfully.")
    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}", exc_info=True)
        tasks_store.update_task(task_id, "failed", error=str(e))

# Endpoints
@app.post("/api/ingest", response_model=TaskResponse, status_code=status.HTTP_202_ACCEPTED)
def ingest_data(request: IngestRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    tasks_store.create_task(task_id)
    
    background_tasks.add_task(
        run_ingestion_task,
        task_id=task_id,
        start_date=request.start_date,
        end_date=request.end_date,
        bbox=request.bbox,
        output_dir=settings.DATA_DIR
    )
    
    task_info = tasks_store.get_task(task_id)
    return TaskResponse(**task_info)

@app.post("/api/analyze", response_model=TaskResponse, status_code=status.HTTP_202_ACCEPTED)
def analyze_drivers(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    tasks_store.create_task(task_id)
    
    background_tasks.add_task(
        run_analysis_task,
        task_id=task_id,
        input_stack=request.stack_path,
        output_dir=request.output_dir
    )
    
    task_info = tasks_store.get_task(task_id)
    return TaskResponse(**task_info)

@app.post("/api/simulate")
def simulate_scenario(request: SimulateRequest):
    if not os.path.exists(request.stack_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Input stack path does not exist: {request.stack_path}"
        )
        
    # Default model directory check
    model_dir = os.path.join(settings.DATA_DIR, "model")
    
    # Generate pixel-level mask from lat/lon bounding box
    try:
        mask = create_mask_from_bbox(request.stack_path, request.bbox)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to generate mask from bounding box: {e}"
        )
        
    if not np.any(mask):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The target intervention bounding box does not intersect with the stack spatial area."
        )
        
    simulator = ScenarioSimulator(model_dir)
    if not simulator.load_model():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load trained model from: {model_dir}. Please train the model first."
        )
        
    try:
        # Run baseline vs perturbed LST inference
        base_lst, pert_lst, delta_lst = simulator.simulate_scenario(
            request.stack_path,
            mask,
            request.intervention_type
        )
        
        # Calculate summary statistics inside the intervention mask zone
        base_mean = float(np.mean(base_lst[mask]))
        pert_mean = float(np.mean(pert_lst[mask]))
        delta_mean = float(np.mean(delta_lst[mask]))
        
        return {
            "baseline_mean_lst": base_mean,
            "perturbed_mean_lst": pert_mean,
            "mean_cooling_delta": delta_mean,
            "intervention_type": request.intervention_type,
            "grid_dimensions": list(base_lst.shape)
        }
    except Exception as e:
        logger.error(f"Simulation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Simulation error: {e}"
        )

@app.post("/api/optimize")
def optimize_placement(request: OptimizeRequest):
    # Convert pydantic models to dictionaries
    candidates_dict = [c.dict() for c in request.candidates]
    
    try:
        results = optimize_intervention_placement(
            candidates=candidates_dict,
            budget_limit=request.budget_limit,
            area_limit=request.area_limit
        )
        
        if results['status'] in ('Optimal', 'Feasible'):
            return results
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Optimization failed with status: {results['status']}"
            )
    except Exception as e:
        logger.error(f"Optimization failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Optimizer error: {e}"
        )

@app.get("/api/tasks/{task_id}", response_model=TaskResponse)
def get_task_status(task_id: str):
    task_info = tasks_store.get_task(task_id)
    if task_info is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task with ID {task_id} not found."
        )
    return TaskResponse(**task_info)
