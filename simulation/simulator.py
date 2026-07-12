import os
import json
import logging
import numpy as np
import torch
import rasterio
from typing import Dict, Tuple, Optional

from modeling.network import CNNLSTMRegressor
from config import settings

logger = logging.getLogger(__name__)

# Standard band order in our aligned stack
BAND_MAP = {
    'lst': 0,
    'ndvi': 1,
    'ndbi': 2,
    'lulc': 3,
    'air_temp': 4,
    'humidity': 5,
    'wind_speed': 6,
    'ghsl': 7,
    'buildings': 8
}

def perturb_features(
    stack_data: np.ndarray,
    mask: np.ndarray,
    intervention_type: str
) -> np.ndarray:
    """Applies feature perturbations to mimic urban heat mitigation interventions.
    
    Args:
        stack_data: Numpy array of shape (C, H, W)
        mask: Boolean mask of shape (H, W) where True indicates the intervention zone
        intervention_type: One of 'green_cover', 'cool_roof', 'albedo_change', 'water_body'
        
    Returns:
        np.ndarray: The perturbed stack data.
    """
    perturbed = stack_data.copy()
    
    if not np.any(mask):
        return perturbed
        
    ndvi_idx = BAND_MAP['ndvi']
    ndbi_idx = BAND_MAP['ndbi']
    lulc_idx = BAND_MAP['lulc']
    
    if intervention_type == 'green_cover':
        # Urban Greening: high vegetation, low built-up, vegetation LULC class
        perturbed[ndvi_idx] = np.where(mask, 0.7, perturbed[ndvi_idx])
        perturbed[ndbi_idx] = np.where(mask, -0.3, perturbed[ndbi_idx])
        perturbed[lulc_idx] = np.where(mask, 1.0, perturbed[lulc_idx]) # Class 1: Trees/vegetation
        
    elif intervention_type == 'cool_roof':
        # Cool Roof: Applied only to building pixels. 
        # Modifies NDVI/NDBI to reflect high albedo reflective surface thermal signatures
        buildings_mask = (stack_data[BAND_MAP['buildings']] > 0) & mask
        perturbed[ndvi_idx] = np.where(buildings_mask, 0.1, perturbed[ndvi_idx])
        perturbed[ndbi_idx] = np.where(buildings_mask, -0.2, perturbed[ndbi_idx])
        
    elif intervention_type == 'albedo_change':
        # General Albedo Increase: lower built-up index (NDBI) in the mask area
        perturbed[ndbi_idx] = np.where(mask, np.clip(perturbed[ndbi_idx] - 0.4, -1.0, 1.0), perturbed[ndbi_idx])
        
    elif intervention_type == 'water_body':
        # Water Body: minimum vegetation and built-up indices, LULC water class
        perturbed[ndvi_idx] = np.where(mask, -0.5, perturbed[ndvi_idx])
        perturbed[ndbi_idx] = np.where(mask, -0.5, perturbed[ndbi_idx])
        perturbed[lulc_idx] = np.where(mask, 0.0, perturbed[lulc_idx]) # Class 0: Water
        
    else:
        logger.warning(f"Unknown intervention type: {intervention_type}. No perturbations applied.")
        
    return perturbed

class ScenarioSimulator:
    """Orchestrates loading the CNN-LSTM model and running intervention scenario inferences."""
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.model: Optional[CNNLSTMRegressor] = None
        self.patch_size = 64
        
    def load_model(self) -> bool:
        """Loads the trained CNN-LSTM model and its metadata."""
        model_path = os.path.join(self.model_dir, "best_model.pth")
        meta_path = os.path.join(self.model_dir, "model_metadata.json")
        
        if not os.path.exists(model_path) or not os.path.exists(meta_path):
            logger.error(f"Trained model files not found in {self.model_dir}")
            return False
            
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            self.patch_size = meta["hyperparameters"]["patch_size"]
            
            # Initialize network matching metadata configurations
            self.model = CNNLSTMRegressor(
                in_channels=9,
                target_height=self.patch_size,
                target_width=self.patch_size
            )
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Model loaded successfully. Configured patch size: {self.patch_size}")
            return True
        except Exception as e:
            logger.error(f"Failed to load simulator model: {e}")
            return False
            
    def run_inference(self, stack_data: np.ndarray) -> np.ndarray:
        """Runs CNN-LSTM model inference on a full-grid or tiled feature stack."""
        if self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
            
        channels, height, width = stack_data.shape
        
        # To handle grids that don't match the model patch size,
        # we run tiled inference with overlap and reconstruct the full grid.
        # This keeps spatial compatibility robust.
        p = self.patch_size
        output_grid = np.zeros((height, width), dtype=np.float32)
        count_grid = np.zeros((height, width), dtype=np.float32)
        
        # Stride of half patch size for smooth blending
        stride = p // 2
        
        with torch.no_grad():
            for y in range(0, height - p + 1, stride):
                for x in range(0, width - p + 1, stride):
                    patch = stack_data[:, y:y+p, x:x+p]
                    
                    # Convert to PyTorch tensor shape: (B, S, C, H, W) -> (1, 1, 9, P, P)
                    tensor_in = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)
                    pred_tensor = self.model(tensor_in)  # Shape: (1, 1, P, P)
                    
                    pred_arr = pred_tensor.squeeze().cpu().numpy()
                    
                    output_grid[y:y+p, x:x+p] += pred_arr
                    count_grid[y:y+p, x:x+p] += 1.0
                    
            # Handle remaining edges if any
            # For simplicity, we divide by count grid where counts > 0
            # and copy original values for pixels near margins
            mask = (count_grid > 0)
            output_grid[mask] /= count_grid[mask]
            
            # For regions not covered by tiled inference, copy raw LST as baseline
            output_grid[~mask] = stack_data[0][~mask]
            
        return output_grid

    def simulate_scenario(
        self,
        stack_path: str,
        mask: np.ndarray,
        intervention_type: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Runs the before-and-after simulation for a given intervention mask.
        
        Returns:
            tuple: (baseline_lst, perturbed_lst, delta_lst)
        """
        logger.info(f"Simulating scenario: {intervention_type}...")
        with rasterio.open(stack_path) as src:
            stack_data = src.read()
            
        # 1. Base inference
        baseline_lst = self.run_inference(stack_data)
        
        # 2. Perturb features
        perturbed_stack = perturb_features(stack_data, mask, intervention_type)
        
        # 3. Perturbed inference
        perturbed_lst = self.run_inference(perturbed_stack)
        
        # 4. Calculate change in temperature
        delta_lst = perturbed_lst - baseline_lst
        
        return baseline_lst, perturbed_lst, delta_lst
