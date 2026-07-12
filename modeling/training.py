import os
import json
import logging
import datetime
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, List, Optional
import rasterio

from modeling.network import CNNLSTMRegressor
from modeling.loss import PhysicsInformedLoss

logger = logging.getLogger(__name__)

class UrbanHeatDataset(Dataset):
    """Dataset extracting spatial patches from aligned raster stack for model training."""
    def __init__(
        self,
        stack_path: str,
        patch_size: int = 64,
        stride: int = 32,
        seq_len: int = 1,
        nodata_val: float = -9999.0
    ):
        self.patch_size = patch_size
        self.seq_len = seq_len
        self.nodata_val = nodata_val
        
        logger.info(f"Loading dataset from stack {stack_path}...")
        if not os.path.exists(stack_path):
            raise FileNotFoundError(f"Raster stack not found at: {stack_path}")
            
        with rasterio.open(stack_path) as src:
            self.data = src.read()  # Shape: (C, H, W)
            
        self.channels, self.height, self.width = self.data.shape
        self.patches = []
        
        # Grid slicing into overlapping patches
        for y in range(0, self.height - patch_size + 1, stride):
            for x in range(0, self.width - patch_size + 1, stride):
                # Calculate nodata fraction in target LST (band 0)
                lst_patch = self.data[0, y:y+patch_size, x:x+patch_size]
                nodata_fraction = np.sum(lst_patch == nodata_val) / lst_patch.size
                
                # Keep patches with at least 50% valid pixels
                if nodata_fraction < 0.5:
                    self.patches.append((y, x))
                    
        logger.info(f"Dataset initialized with {len(self.patches)} valid patches of size {patch_size}x{patch_size}.")
        
    def __len__(self) -> int:
        return len(self.patches)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y, x = self.patches[idx]
        patch = self.data[:, y:y+self.patch_size, x:x+self.patch_size].copy()
        
        # Target: LST is band 0 (shape: 1, H_p, W_p)
        target = patch[0:1, :, :]
        
        # Features: Full stack (including features in bands 1-8).
        # We pass the full patch (bands 0-8) as features since loss needs to slice channels.
        features = np.expand_dims(patch, axis=0)  # Shape: (S, C, H_p, W_p) with S=1
        
        return torch.tensor(features, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

def evaluate_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    nodata_val: float = -9999.0
) -> Dict[str, float]:
    """Computes R², RMSE, and MAE on valid non-nodata pixels."""
    mask = (y_true != nodata_val)
    if not np.any(mask):
        return {"rmse": 999.0, "mae": 999.0, "r2": -999.0}
        
    y_p = y_pred[mask]
    y_t = y_true[mask]
    
    mae = float(np.mean(np.abs(y_p - y_t)))
    mse = float(np.mean(np.square(y_p - y_t)))
    rmse = float(np.sqrt(mse))
    
    # Calculate R²
    y_bar = np.mean(y_t)
    total_ss = np.sum(np.square(y_t - y_bar))
    residual_ss = np.sum(np.square(y_t - y_p))
    
    r2 = float(1.0 - (residual_ss / total_ss)) if total_ss > 0 else 0.0
    
    return {"rmse": rmse, "mae": mae, "r2": r2}

def train_model(
    stack_path: str,
    output_dir: str,
    epochs: int = 15,
    batch_size: int = 4,
    learning_rate: float = 0.001,
    lambda_phys: float = 0.01,
    patch_size: int = 64,
    val_split: float = 0.2
) -> Dict[str, Any]:
    """Orchestrates model training, evaluation, and serialization."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Automatic device detection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Training on device: {device}")
    
    # Load dataset
    dataset = UrbanHeatDataset(stack_path, patch_size=patch_size)
    if len(dataset) == 0:
        raise ValueError("No patches could be extracted from input stack. Bounding box might be too small.")
        
    # Split into train/validation sets
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    
    # Initialize network
    model = CNNLSTMRegressor(
        in_channels=dataset.channels,
        target_height=patch_size,
        target_width=patch_size
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = PhysicsInformedLoss(lambda_phys=lambda_phys)
    
    best_val_rmse = float('inf')
    best_metrics = {}
    
    logger.info("Starting model training loop...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_total_loss = 0.0
        train_data_loss = 0.0
        train_phys_loss = 0.0
        
        for features, target in train_loader:
            features = features.to(device)
            target = target.to(device)
            
            optimizer.zero_grad()
            
            # Predict
            predictions = model(features)
            
            # Calculate combined loss
            # For physical loss calculations, we pass the features of the last sequence step
            loss, d_loss, p_loss = criterion(predictions, target, features[:, -1])
            
            loss.backward()
            optimizer.step()
            
            train_total_loss += loss.item() * features.size(0)
            train_data_loss += d_loss.item() * features.size(0)
            train_phys_loss += p_loss.item() * features.size(0)
            
        train_total_loss /= len(train_set)
        train_data_loss /= len(train_set)
        train_phys_loss /= len(train_set)
        
        # Validation Loop
        model.eval()
        val_preds, val_targets = [], []
        
        with torch.no_grad():
            for features, target in val_loader:
                features = features.to(device)
                predictions = model(features)
                
                val_preds.append(predictions.cpu().numpy())
                val_targets.append(target.numpy())
                
        if val_preds:
            val_preds_arr = np.concatenate(val_preds, axis=0)
            val_targets_arr = np.concatenate(val_targets, axis=0)
            metrics = evaluate_metrics(val_preds_arr, val_targets_arr)
        else:
            metrics = {"rmse": 999.0, "mae": 999.0, "r2": 0.0}
            
        logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_total_loss:.4f} (Data: {train_data_loss:.4f}, Phys: {train_phys_loss:.4f}) | Val RMSE: {metrics['rmse']:.3f}°C, R²: {metrics['r2']:.3f}")
        
        # Save best model checkpoint
        if metrics['rmse'] < best_val_rmse:
            best_val_rmse = metrics['rmse']
            best_metrics = metrics
            
            # Serialize weights
            model_path = os.path.join(output_dir, "best_model.pth")
            torch.save(model.state_dict(), model_path)
            
            # Serialize metadata
            metadata = {
                "model_type": "CNN-LSTM Physics-Informed Regressor",
                "training_timestamp": datetime.datetime.now().isoformat(),
                "hyperparameters": {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "lambda_phys": lambda_phys,
                    "patch_size": patch_size
                },
                "metrics": {
                    "val_rmse": float(metrics['rmse']),
                    "val_mae": float(metrics['mae']),
                    "val_r2": float(metrics['r2']),
                    "train_total_loss": float(train_total_loss),
                    "train_data_loss": float(train_data_loss),
                    "train_physics_loss": float(train_phys_loss)
                }
            }
            
            meta_path = os.path.join(output_dir, "model_metadata.json")
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=4)
                
    logger.info(f"Training completed. Best Validation RMSE: {best_val_rmse:.3f}°C.")
    return best_metrics
