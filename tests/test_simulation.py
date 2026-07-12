import os
import json
import pytest
import numpy as np

# Skip the entire test module if torch, pulp or rasterio is missing
pytest.importorskip("torch")
pytest.importorskip("pulp")
pytest.importorskip("rasterio")

import torch
import rasterio
from rasterio.transform import from_origin

from simulation.simulator import perturb_features, ScenarioSimulator
from simulation.optimizer import optimize_intervention_placement
from modeling.network import CNNLSTMRegressor

def create_dummy_stack_file(path: str, height: int = 16, width: int = 16):
    """Creates a small dummy multi-band stack raster for simulation testing."""
    transform = from_origin(76.5, 29.5, 0.05, 0.05)
    np.random.seed(42)
    
    # 9 bands
    lst = np.random.uniform(30.0, 40.0, (height, width))
    ndvi = np.random.uniform(0.1, 0.3, (height, width))  # low vegetation initially
    ndbi = np.random.uniform(0.2, 0.5, (height, width))  # high built-up initially
    lulc = np.full((height, width), 6.0)  # built-up initially
    air_temp = np.full((height, width), 30.0)
    humidity = np.full((height, width), 50.0)
    wind_speed = np.full((height, width), 2.0)
    ghsl = np.full((height, width), 0.8)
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

def create_dummy_trained_model(model_dir: str):
    """Serializes a dummy trained model and metadata for simulation testing."""
    os.makedirs(model_dir, exist_ok=True)
    model = CNNLSTMRegressor(in_channels=9, target_height=16, target_width=16)
    
    # Save weights
    torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pth"))
    
    # Save metadata
    meta = {
        "model_type": "CNN-LSTM Physics-Informed Regressor",
        "hyperparameters": {
            "patch_size": 16
        }
    }
    with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

def test_perturb_features():
    """Verify that applying perturbations alters the target bands correctly in masked pixels."""
    np.random.seed(42)
    height, width = 10, 10
    dummy_stack = np.zeros((9, height, width), dtype=np.float32)
    
    # Set building band to 1.0 (some buildings present)
    dummy_stack[8] = np.ones((height, width))
    
    # Mask covers the left half of the grid
    mask = np.zeros((height, width), dtype=bool)
    mask[:, :5] = True
    
    # 1. Test Greening
    green_stack = perturb_features(dummy_stack, mask, 'green_cover')
    # Check that in masked area, ndvi is 0.7, ndbi is -0.3, and lulc is 1
    assert np.all(green_stack[1, :, :5] == 0.7)
    assert np.all(green_stack[2, :, :5] == -0.3)
    assert np.all(green_stack[3, :, :5] == 1.0)
    # Check that outside the mask, values remain unchanged (0.0)
    assert np.all(green_stack[1, :, 5:] == 0.0)
    
    # 2. Test Water Body
    water_stack = perturb_features(dummy_stack, mask, 'water_body')
    assert np.all(water_stack[1, :, :5] == -0.5)
    assert np.all(water_stack[3, :, :5] == 0.0)  # Class 0: Water
    
    # 3. Test Cool Roof
    cool_stack = perturb_features(dummy_stack, mask, 'cool_roof')
    # Should modify NDVI to 0.1 and NDBI to -0.2 on building pixels inside mask
    assert np.all(cool_stack[1, :, :5] == 0.1)
    assert np.all(cool_stack[2, :, :5] == -0.2)

def test_scenario_simulator(tmp_path):
    """Verify simulator re-inference pipelines and shape outcomes using dummy models."""
    model_dir = os.path.join(tmp_path, "model")
    stack_path = os.path.join(tmp_path, "stack.tif")
    
    create_dummy_trained_model(model_dir)
    create_dummy_stack_file(stack_path, height=16, width=16)
    
    simulator = ScenarioSimulator(model_dir)
    success = simulator.load_model()
    assert success
    
    # Mask covers center pixels
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:12, 4:12] = True
    
    base_lst, pert_lst, delta_lst = simulator.simulate_scenario(stack_path, mask, 'green_cover')
    
    # Dimensions should match input shape
    assert base_lst.shape == (16, 16)
    assert pert_lst.shape == (16, 16)
    assert delta_lst.shape == (16, 16)
    assert np.allclose(delta_lst, pert_lst - base_lst)

def test_optimize_intervention_placement():
    """Verify knapsack solver selects optimal candidate combinations within budgets."""
    candidates = [
        {
            "id": 1,
            "name": "Zone A Greening",
            "cost": 10.0,
            "area": 5.0,
            "cooling_impact": 1.2,
            "intervention_type": "green_cover"
        },
        {
            "id": 2,
            "name": "Zone B Cool Roof",
            "cost": 50.0,
            "area": 20.0,
            "cooling_impact": 0.5,
            "intervention_type": "cool_roof"
        },
        {
            "id": 3,
            "name": "Zone C Water Body",
            "cost": 15.0,
            "area": 8.0,
            "cooling_impact": 1.8,
            "intervention_type": "water_body"
        }
    ]
    
    # Scenario: budget of 30, max area of 15.
    # Selected should be Candidates 1 and 3 (total cost: 25, total area: 13, cooling: 3.0)
    # Candidate 2 is excluded (exceeds budget and area, and has poor ROI).
    results = optimize_intervention_placement(
        candidates=candidates,
        budget_limit=30.0,
        area_limit=15.0
    )
    
    assert results['status'] == 'Optimal'
    assert len(results['selections']) == 2
    
    selected_ids = [c['id'] for c in results['selections']]
    assert 1 in selected_ids
    assert 3 in selected_ids
    assert 2 not in selected_ids
    
    assert results['total_cost'] == 25.0
    assert results['total_area'] == 13.0
    assert results['total_cooling'] == 3.0
