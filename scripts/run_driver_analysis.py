import argparse
import logging
import os
import sys
import json

# Add workspace root to PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import settings
from driver_analysis.attributions import (
    load_aligned_stack,
    preprocess_data,
    train_xgboost,
    explain_drivers,
    save_attribution_rasters
)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("run_driver_analysis")

def main():
    parser = argparse.ArgumentParser(description="Urban Heat AI Driver Analysis & Attribution Pipeline")
    parser.add_argument("--input-stack", type=str, help="Path to input aligned raster stack (GeoTIFF)")
    parser.add_argument("--output-dir", type=str, help="Directory to save JSON rankings and SHAP GeoTIFF")
    parser.add_argument("--dry-run", action="store_true", help="Validates arguments and exits without processing")
    
    args = parser.parse_args()
    
    # 1. Resolve paths
    input_stack = args.input_stack or os.path.join(settings.DATA_DIR, "aligned_stack.tif")
    output_dir = args.output_dir or os.path.join(settings.DATA_DIR, "drivers")
    
    logger.info(f"Input stack path: {input_stack}")
    logger.info(f"Output directory: {output_dir}")
    
    if args.dry_run:
        if not os.path.exists(input_stack) and not args.input_stack:
            logger.warning(f"Default input stack '{input_stack}' does not exist (expected for dry-run if not yet generated).")
        logger.info("Dry run check passed. Arguments valid.")
        sys.exit(0)
        
    if not os.path.exists(input_stack):
        logger.error(f"Input stack file not found: {input_stack}. Please run data acquisition first.")
        sys.exit(1)
        
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # 2. Load aligned stack
        stack_data, meta = load_aligned_stack(input_stack)
        band_names = meta.get('descriptions', [])
        
        # 3. Preprocess to tabular format
        X, y, valid_mask, height, width = preprocess_data(stack_data, band_names)
        
        # 4. Train XGBoost model
        model = train_xgboost(X, y)
        
        # 5. Explain drivers using SHAP
        shap_values, global_rankings, zonal_rankings = explain_drivers(model, X)
        
        # 6. Save JSON rankings
        global_json_path = os.path.join(output_dir, "driver_rankings_global.json")
        zonal_json_path = os.path.join(output_dir, "driver_rankings_zonal.json")
        
        with open(global_json_path, "w") as f:
            json.dump(global_rankings, f, indent=4)
        logger.info(f"Saved global driver rankings to {global_json_path}")
        
        with open(zonal_json_path, "w") as f:
            json.dump(zonal_rankings, f, indent=4)
        logger.info(f"Saved zonal driver rankings to {zonal_json_path}")
        
        # 7. Save SHAP attribution raster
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
        
        logger.info("Driver analysis pipeline completed successfully.")
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
