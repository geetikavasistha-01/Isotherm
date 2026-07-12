import os
import json
import pytest
import numpy as np

# Skip the entire test module if torch, rasterio or geopandas is missing
pytest.importorskip("torch")
pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

import torch
import torch.nn as nn
import rasterio
from rasterio.transform import from_origin

from modeling.physical_features import (
    compute_albedo_proxy,
    compute_emissivity_proxy,
    compute_sky_view_factor_proxy,
    compute_evapotranspiration_proxy
)
from modeling.network import CNNLSTMRegressor
from modeling.loss import PhysicsInformedLoss
from modeling.training import UrbanHeatDataset, evaluate_metrics, train_model

def create_synthetic_stack_large(path: str, height: int = 150, width: int = 150):
    """Creates a synthetic multi-band stack for patch extraction tests."""
    transform = from_origin(76.5, 29.5, 0.01, 0.01)
    np.random.seed(42)
    
    # Generate 9 bands
    lst = np.random.uniform(25.0, 45.0, (height, width))
    ndvi = np.random.uniform(0.1, 0.8, (height, width))
    ndbi = np.random.uniform(-0.5, 0.5, (height, width))
    lulc = np.random.choice([0.0, 1.0, 6.0], size=(height, width)).astype(float)
    air_temp = np.random.uniform(28.0, 35.0, (height, width))
    humidity = np.random.uniform(40.0, 70.0, (height, width))
    wind_speed = np.random.uniform(1.0, 5.0, (height, width))
    ghsl = np.random.uniform(0.0, 1.0, (height, width))
    buildings = np.random.choice([0.0, 1.0], size=(height, width)).astype(float)
    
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
            band_names = ['lst', 'ndvi', 'ndbi', 'lulc', 'air_temp', 'humidity', 'wind_speed', 'ghsl', 'buildings']
            dst.set_band_description(idx, band_names[idx - 1])

def test_physical_proxies():
    """Verify physical feature equations return values inside standard physical bounds."""
    # Albedo limits
    assert compute_albedo_proxy(1.0, -0.5) == pytest.approx(0.05)
    assert compute_albedo_proxy(1.0, -1.5) == pytest.approx(0.0)
    assert compute_albedo_proxy(0.0, 1.0) == pytest.approx(0.5)
    
    # Emissivity limits
    assert compute_emissivity_proxy(0.1) == pytest.approx(0.97)
    assert compute_emissivity_proxy(0.6) == pytest.approx(0.99)
    
    # SVF limits
    assert compute_sky_view_factor_proxy(0.0) == pytest.approx(1.0)
    assert compute_sky_view_factor_proxy(1.0) == pytest.approx(0.3)
    
    # ET proxy
    assert compute_evapotranspiration_proxy(0.8, 50.0) == pytest.approx(0.4)

def test_cnn_lstm_shape():
    """Verify CNNLSTMRegressor accepts spatio-temporal tensor shapes and decodes correctly."""
    batch_size = 2
    sequence_length = 1
    channels = 9
    height = 64
    width = 64
    
    model = CNNLSTMRegressor(
        in_channels=channels,
        target_height=height,
        target_width=width,
        hidden_dim=32
    )
    
    # Input shape: (B, S, C, H, W)
    dummy_input = torch.randn(batch_size, sequence_length, channels, height, width)
    
    # Forward pass
    output = model(dummy_input)
    
    # Output shape should be: (B, 1, H, W)
    assert output.shape == (batch_size, 1, height, width)

def test_physics_informed_loss():
    """Verify combined physics loss functions are differentiable and valid."""
    criterion = PhysicsInformedLoss(lambda_phys=0.1)
    
    # Dummy tensors
    pred_lst = torch.randn(2, 1, 32, 32, requires_grad=True)
    true_lst = torch.randn(2, 1, 32, 32)
    # Shape: (B, C, H, W)
    features = torch.randn(2, 9, 32, 32)
    
    # Check loss forward pass
    total_loss, d_loss, p_loss = criterion(pred_lst, true_lst, features)
    
    assert total_loss > 0
    assert total_loss.requires_grad
    assert p_loss.requires_grad
    
    # Backward pass check
    total_loss.backward()
    assert pred_lst.grad is not None

def test_urban_heat_dataset(tmp_path):
    """Verify patch extraction datasets yield correct item dimensions."""
    stack_path = os.path.join(tmp_path, "large_stack.tif")
    create_synthetic_stack_large(stack_path, height=80, width=80)
    
    dataset = UrbanHeatDataset(stack_path, patch_size=32, stride=16)
    
    # Check dataset length (for 80x80 grid, patch=32, stride=16: 4 steps in each axis = 16 patches)
    assert len(dataset) > 0
    
    features, target = dataset[0]
    
    # Features shape: (S, C, H_p, W_p) -> (1, 9, 32, 32)
    assert features.shape == (1, 9, 32, 32)
    # Target shape: (1, H_p, W_p) -> (1, 32, 32)
    assert target.shape == (1, 32, 32)

def test_training_loop(tmp_path):
    """Verify model training run successfully on synthetic inputs."""
    stack_path = os.path.join(tmp_path, "large_stack.tif")
    create_synthetic_stack_large(stack_path, height=80, width=80)
    
    output_dir = os.path.join(tmp_path, "model_checkpoints")
    
    # Train model for 1 epoch
    metrics = train_model(
        stack_path=stack_path,
        output_dir=output_dir,
        epochs=1,
        batch_size=2,
        learning_rate=0.01,
        lambda_phys=0.05,
        patch_size=32,
        val_split=0.2
    )
    
    assert "rmse" in metrics
    assert "r2" in metrics
    
    # Verify outputs saved
    assert os.path.exists(os.path.join(output_dir, "best_model.pth"))
    assert os.path.exists(os.path.join(output_dir, "model_metadata.json"))
    
    with open(os.path.join(output_dir, "model_metadata.json"), "r") as f:
        meta = json.load(f)
        assert meta["model_type"] == "CNN-LSTM Physics-Informed Regressor"
        assert meta["hyperparameters"]["lambda_phys"] == 0.05
