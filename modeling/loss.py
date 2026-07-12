import torch
import torch.nn as nn
from typing import Tuple

class PhysicsInformedLoss(nn.Module):
    """Custom physics-informed loss function for LST prediction.
    
    Combines empirical LST data loss (MSE) with physical consistency loss (SEB Residual).
    """
    def __init__(self, lambda_phys: float = 0.01):
        super().__init__()
        self.lambda_phys = lambda_phys
        self.mse = nn.MSELoss()
        
    def forward(
        self,
        pred_lst: torch.Tensor,
        true_lst: torch.Tensor,
        features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculates combined data and physical loss.
        
        Args:
            pred_lst: Predicted LST grid (B, 1, H, W)
            true_lst: Target ground truth LST grid (B, 1, H, W)
            features: Input features stack (B, C, H, W)
                      C=9 channels: lst, ndvi, ndbi, lulc, air_temp, humidity, wind_speed, ghsl, buildings
                      
        Returns:
            tuple: (total_loss, data_loss, physics_loss)
        """
        # 1. Standard empirical data loss (MSE)
        # Mask out nodata pixels (-9999.0) in the ground truth
        valid_mask = (true_lst != -9999.0)
        
        if valid_mask.sum() > 0:
            data_loss = self.mse(pred_lst[valid_mask], true_lst[valid_mask])
        else:
            data_loss = self.mse(pred_lst, pred_lst) * 0.0  # Zero loss if no valid pixels
            
        # 2. Physics-consistency loss (Surface Energy Balance residual)
        # Extract individual feature bands (adding sequence/batch dimensions safety)
        ndvi = features[:, 1, :, :].unsqueeze(1)
        ndbi = features[:, 2, :, :].unsqueeze(1)
        air_temp = features[:, 4, :, :].unsqueeze(1)
        humidity = features[:, 5, :, :].unsqueeze(1)
        wind_speed = features[:, 6, :, :].unsqueeze(1)
        
        # Calculate physical albedo and emissivity
        albedo = torch.clamp(0.3 * (1.0 - ndvi) + 0.1 * ndbi + 0.1, 0.0, 0.9)
        
        pv = torch.square(torch.clamp((ndvi - 0.2) / 0.3, 0.0, 1.0))
        emissivity = 0.004 * pv + 0.986
        
        # Differentiable thresholds for emissivity
        emissivity = torch.where(ndvi < 0.2, torch.tensor(0.97, device=ndvi.device, dtype=ndvi.dtype), emissivity)
        emissivity = torch.where(ndvi > 0.5, torch.tensor(0.99, device=ndvi.device, dtype=ndvi.dtype), emissivity)
        
        # Calculate Net Radiation (Rn)
        pred_lst_k = pred_lst + 273.15  # LST in Kelvin
        sigma = 5.67e-8  # Stefan-Boltzmann constant
        rs = 600.0  # Incoming shortwave solar radiation (W/m2)
        rld = 300.0  # Incoming longwave atmospheric radiation (W/m2)
        rn = (1.0 - albedo) * rs + emissivity * (rld - sigma * torch.pow(pred_lst_k, 4))
        
        # Sensible Heat Flux (H)
        # Using rho*Cp ~ 1200 J/(m3 K) and aerodynamic resistance ra ~ 250 / (1 + wind_speed)
        # H = 4.8 * (LST_C - T_air_C) * (1 + wind_speed)
        h = 4.8 * (pred_lst - air_temp) * (1.0 + wind_speed)
        
        # Latent Heat Flux (LE) (proxy model)
        le = 100.0 * ndvi * (1.0 - humidity / 100.0)
        
        # Ground Heat Flux (G) = 0.15 * Rn
        # SEB Residual = Rn - H - LE - G = 0.85 * Rn - H - LE
        seb_residual = 0.85 * rn - h - le
        
        # Calculate physics loss only on valid pixels
        if valid_mask.sum() > 0:
            physics_loss = torch.mean(torch.square(seb_residual[valid_mask]))
        else:
            physics_loss = torch.tensor(0.0, device=pred_lst.device, dtype=pred_lst.dtype)
            
        # Total combined loss
        total_loss = data_loss + self.lambda_phys * physics_loss
        
        return total_loss, data_loss, physics_loss
