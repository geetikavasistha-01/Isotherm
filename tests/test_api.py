import os
import pytest
from unittest.mock import patch, MagicMock
import numpy as np

# Skip the entire test module if fastapi, torch, pulp, or rasterio is missing
pytest.importorskip("fastapi")
pytest.importorskip("torch")
pytest.importorskip("pulp")
pytest.importorskip("rasterio")

from fastapi.testclient import TestClient
from api.main import app, create_mask_from_bbox
from api.tasks_store import tasks_store

client = TestClient(app)

def test_ingest_endpoint_status():
    """Verify /api/ingest schedules a task and returns 202 Accepted status."""
    payload = {
        "start_date": "2023-05-01",
        "end_date": "2023-05-15",
        "bbox": [76.5, 27.0, 78.5, 29.5]
    }
    # Mocking the background task worker execution
    with patch("api.main.run_ingestion_task") as mock_worker:
        response = client.post("/api/ingest", json=payload)
        
        assert response.status_code == 202
        data = response.json()
        assert "task_id" in data
        assert data["status"] == "pending"

def test_ingest_endpoint_invalid_bbox():
    """Verify /api/ingest rejects invalid bounding boxes with 422 Unprocessable Entity."""
    payload = {
        "start_date": "2023-05-01",
        "end_date": "2023-05-15",
        "bbox": [78.5, 27.0, 76.5, 29.5]  # min_lon > max_lon
    }
    response = client.post("/api/ingest", json=payload)
    assert response.status_code == 422

def test_analyze_endpoint_status():
    """Verify /api/analyze queues analysis and reports task status."""
    payload = {
        "stack_path": "/fake/path/aligned_stack.tif",
        "output_dir": "/fake/output"
    }
    with patch("api.main.run_analysis_task") as mock_worker:
        response = client.post("/api/analyze", json=payload)
        
        assert response.status_code == 202
        data = response.json()
        assert "task_id" in data
        assert data["status"] == "pending"

def test_get_task_status_endpoint():
    """Verify /api/tasks/{task_id} retrieves task details."""
    task_id = "test-task-123"
    tasks_store.create_task(task_id)
    
    response = client.get(f"/api/tasks/{task_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["task_id"] == task_id
    assert data["status"] == "pending"
    
    # Task not found
    response_not_found = client.get("/api/tasks/nonexistent-task-id")
    assert response_not_found.status_code == 404

def test_optimize_endpoint():
    """Verify /api/optimize selects optimal intervention choices."""
    payload = {
        "candidates": [
            {
                "id": "c1",
                "name": "Zone A Greening",
                "cost": 10.0,
                "area": 5.0,
                "cooling_impact": 1.5,
                "intervention_type": "green_cover"
            },
            {
                "id": "c2",
                "name": "Zone B Cool Roof",
                "cost": 50.0,
                "area": 20.0,
                "cooling_impact": 0.5,
                "intervention_type": "cool_roof"
            }
        ],
        "budget_limit": 20.0,
        "area_limit": 10.0
    }
    
    response = client.post("/api/optimize", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "Optimal"
    assert len(data["selections"]) == 1
    assert data["selections"][0]["id"] == "c1"
    assert data["total_cost"] == 10.0

@patch("api.main.create_mask_from_bbox")
@patch("api.main.ScenarioSimulator")
def test_simulate_endpoint(mock_simulator_class, mock_create_mask):
    """Verify /api/simulate loads model and returns mean baseline and cooling statistics."""
    # Setup mocks
    mock_mask = np.zeros((16, 16), dtype=bool)
    mock_mask[2:8, 2:8] = True
    mock_create_mask.return_value = mock_mask
    
    mock_simulator = MagicMock()
    mock_simulator.load_model.return_value = True
    
    # Mocking simulator.simulate_scenario outputs
    base_lst = np.full((16, 16), 35.0, dtype=np.float32)
    pert_lst = np.full((16, 16), 33.5, dtype=np.float32)
    delta_lst = pert_lst - base_lst
    mock_simulator.simulate_scenario.return_value = (base_lst, pert_lst, delta_lst)
    
    mock_simulator_class.return_value = mock_simulator
    
    payload = {
        "stack_path": "/fake/path/aligned_stack.tif",
        "intervention_type": "green_cover",
        "bbox": [76.5, 27.0, 78.5, 29.5]
    }
    
    with patch("os.path.exists", return_value=True):
        response = client.post("/api/simulate", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["baseline_mean_lst"] == 35.0
        assert data["perturbed_mean_lst"] == 33.5
        assert data["mean_cooling_delta"] == -1.5
        assert data["intervention_type"] == "green_cover"
