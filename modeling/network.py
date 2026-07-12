import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

class CNNLSTMRegressor(nn.Module):
    """Spatio-temporal deep learning model for LST prediction.
    
    CNN Encoder extracts spatial features, LSTM decodes temporal history,
    and a CNN Decoder upsamples bottleneck features back to the target LST grid.
    """
    def __init__(
        self,
        in_channels: int,
        target_height: int,
        target_width: int,
        hidden_dim: int = 128
    ):
        super().__init__()
        self.in_channels = in_channels
        self.target_height = target_height
        self.target_width = target_width
        self.hidden_dim = hidden_dim
        
        # Spatial Encoder (CNN)
        self.enc_conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(16)
        
        self.enc_conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(32)
        
        self.enc_conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.enc_bn3 = nn.BatchNorm2d(64)
        
        # Calculate latent size (downsampled by 4x via pooling)
        self.down_h = max(1, target_height // 4)
        self.down_w = max(1, target_width // 4)
        self.latent_dim = 64 * self.down_h * self.down_w
        
        logger.info(f"Initialized CNN-LSTM: Target Size {target_height}x{target_width}, Latent Bottleneck: {self.down_h}x{self.down_w} (dim={self.latent_dim})")
        
        # Temporal Encoder (LSTM)
        self.lstm = nn.LSTM(
            input_size=self.latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )
        
        # Spatial Decoder (Upsampling + CNN)
        self.dec_fc = nn.Linear(hidden_dim, self.latent_dim)
        
        self.dec_conv1 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(32)
        
        self.dec_conv2 = nn.Conv2d(32, 16, kernel_size=3, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(16)
        
        self.dec_conv3 = nn.Conv2d(16, 1, kernel_size=3, padding=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (B, S, C, H, W)
               B = Batch size
               S = Sequence length (temporal steps)
               C = Channels (input bands)
               H = Grid Height
               W = Grid Width
               
        Returns:
            torch.Tensor: Predicted temperature grid of shape (B, 1, H, W)
        """
        B, S, C, H, W = x.shape
        
        # 1. Flatten Batch and Sequence dimension to feed to 2D CNN
        x_flat = x.view(B * S, C, H, W)
        
        # Convolutional contraction path
        h1 = F.relu(self.enc_bn1(self.enc_conv1(x_flat)))
        h1_pool = F.max_pool2d(h1, kernel_size=2, stride=2)
        
        h2 = F.relu(self.enc_bn2(self.enc_conv2(h1_pool)))
        h2_pool = F.max_pool2d(h2, kernel_size=2, stride=2)
        
        h3 = F.relu(self.enc_bn3(self.enc_conv3(h2_pool)))
        
        # Force the exact downsampled shape using adaptive pooling
        h3_pool = F.adaptive_avg_pool2d(h3, (self.down_h, self.down_w))
        
        # 2. Reshape back into sequences for LSTM
        # Shape: (B, S, latent_dim)
        latent = h3_pool.view(B, S, -1)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(latent)
        # Take the output of the last sequence step
        last_step = lstm_out[:, -1, :]  # Shape: (B, hidden_dim)
        
        # 3. Spatial expansion path (Decoder)
        dec_latent = F.relu(self.dec_fc(last_step))
        dec_spatial = dec_latent.view(B, 64, self.down_h, self.down_w)
        
        d1 = F.relu(self.dec_bn1(self.dec_conv1(dec_spatial)))
        # Upsample 2x (halfway)
        d1_up = F.interpolate(
            d1,
            size=(max(1, self.target_height // 2), max(1, self.target_width // 2)),
            mode='bilinear',
            align_corners=False
        )
        
        d2 = F.relu(self.dec_bn2(self.dec_conv2(d1_up)))
        # Upsample to target grid size
        d2_up = F.interpolate(
            d2,
            size=(self.target_height, self.target_width),
            mode='bilinear',
            align_corners=False
        )
        
        # Final prediction layer
        output = self.dec_conv3(d2_up)  # Shape: (B, 1, H, W)
        return output
