from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional, Union

class IngestRequest(BaseModel):
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    end_date: str = Field(..., description="End date in YYYY-MM-DD format")
    bbox: List[float] = Field(..., description="Bounding box [min_lon, min_lat, max_lon, max_lat]")

    @validator('bbox')
    def validate_bbox(cls, v):
        if len(v) != 4:
            raise ValueError("Bounding box must contain exactly 4 values: [min_lon, min_lat, max_lon, max_lat]")
        min_lon, min_lat, max_lon, max_lat = v
        if not (-180 <= min_lon <= 180 and -180 <= max_lon <= 180):
            raise ValueError("Longitudes must be between -180 and 180")
        if not (-90 <= min_lat <= 90 and -90 <= max_lat <= 90):
            raise ValueError("Latitudes must be between -90 and 90")
        if min_lon >= max_lon:
            raise ValueError("min_lon must be less than max_lon")
        if min_lat >= max_lat:
            raise ValueError("min_lat must be less than max_lat")
        return v

class AnalyzeRequest(BaseModel):
    stack_path: str = Field(..., description="Path to the aligned multi-band geotiff stack")
    output_dir: str = Field(..., description="Directory to save driver analysis results")

class SimulateRequest(BaseModel):
    stack_path: str = Field(..., description="Path to the aligned stack geotiff")
    intervention_type: str = Field(..., description="One of 'green_cover', 'cool_roof', 'albedo_change', 'water_body'")
    bbox: List[float] = Field(..., description="Bounding box [min_lon, min_lat, max_lon, max_lat] specifying intervention zone")

    @validator('intervention_type')
    def validate_intervention(cls, v):
        allowed = {'green_cover', 'cool_roof', 'albedo_change', 'water_body'}
        if v not in allowed:
            raise ValueError(f"Intervention type must be one of {allowed}")
        return v

    @validator('bbox')
    def validate_bbox(cls, v):
        if len(v) != 4:
            raise ValueError("Bounding box must contain exactly 4 values")
        return v

class OptimizeCandidate(BaseModel):
    id: Union[int, str] = Field(..., description="Unique ID for candidate zone")
    name: str = Field(..., description="Name of candidate zone")
    cost: float = Field(..., gt=0, description="Cost of intervention")
    area: float = Field(..., gt=0, description="Area of intervention")
    cooling_impact: float = Field(..., gt=0, description="Positive representation of cooling impact (e.g. absolute temperature reduction)")
    intervention_type: str = Field(..., description="Type of intervention")

class OptimizeRequest(BaseModel):
    candidates: List[OptimizeCandidate] = Field(..., description="List of candidate zones")
    budget_limit: float = Field(..., gt=0, description="Maximum budget limit")
    area_limit: float = Field(..., gt=0, description="Maximum area limit")

class TaskResponse(BaseModel):
    task_id: str = Field(..., description="Unique ID tracking background execution")
    status: str = Field(..., description="One of: pending, running, completed, failed")
    result: Optional[Any] = Field(None, description="Task results if completed")
    error: Optional[str] = Field(None, description="Failure logs/errors if failed")
