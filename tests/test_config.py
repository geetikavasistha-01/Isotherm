import os
import pytest

# Skip module if dependencies are missing (e.g. in basic CI collect-only environment)
pydantic = pytest.importorskip("pydantic")
pydantic_settings = pytest.importorskip("pydantic_settings")

from pydantic import ValidationError
from config.settings import Settings

def test_default_settings():
    """Verify default configurations are correct and load without error."""
    settings = Settings()
    assert settings.DATA_DIR == "data"
    assert settings.LOG_LEVEL == "INFO"
    assert settings.STUDY_REGION_BBOX == [76.5, 27.0, 78.5, 29.5]
    assert settings.START_DATE == "2023-01-01"
    assert settings.END_DATE == "2023-12-31"

def test_settings_env_override(monkeypatch):
    """Verify environment variables successfully override defaults."""
    monkeypatch.setenv("DATA_DIR", "custom_data")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("STUDY_REGION_BBOX", "[70.0, 20.0, 75.0, 25.0]")
    monkeypatch.setenv("START_DATE", "2022-06-01")
    monkeypatch.setenv("END_DATE", "2022-08-31")
    
    settings = Settings()
    assert settings.DATA_DIR == "custom_data"
    assert settings.LOG_LEVEL == "DEBUG"
    assert settings.STUDY_REGION_BBOX == [70.0, 20.0, 75.0, 25.0]
    assert settings.START_DATE == "2022-06-01"
    assert settings.END_DATE == "2022-08-31"

def test_invalid_bbox_length():
    """Verify bounding box with invalid number of elements is rejected."""
    with pytest.raises(ValidationError) as excinfo:
        Settings(STUDY_REGION_BBOX=[76.5, 27.0, 78.5])
    assert "STUDY_REGION_BBOX must contain exactly 4 float values" in str(excinfo.value)

def test_invalid_bbox_longitude_bounds():
    """Verify bounding box is rejected if min_lon >= max_lon."""
    # min_lon (78.5) > max_lon (76.5)
    with pytest.raises(ValidationError) as excinfo:
        Settings(STUDY_REGION_BBOX=[78.5, 27.0, 76.5, 29.5])
    assert "min_lon (78.5) must be less than max_lon (76.5)" in str(excinfo.value)

def test_invalid_bbox_latitude_bounds():
    """Verify bounding box is rejected if min_lat >= max_lat."""
    # min_lat (29.5) > max_lat (27.0)
    with pytest.raises(ValidationError) as excinfo:
        Settings(STUDY_REGION_BBOX=[76.5, 29.5, 78.5, 27.0])
    assert "min_lat (29.5) must be less than max_lat (27.0)" in str(excinfo.value)

def test_invalid_bbox_out_of_range():
    """Verify geographic range limits are enforced."""
    with pytest.raises(ValidationError) as excinfo:
        Settings(STUDY_REGION_BBOX=[-190.0, 27.0, 78.5, 29.5])
    assert "Longitude must be between -180.0 and 180.0" in str(excinfo.value)

def test_invalid_date_format():
    """Verify malformed date formats are rejected."""
    with pytest.raises(ValidationError) as excinfo:
        Settings(START_DATE="2023/01/01")
    assert "is not in YYYY-MM-DD format" in str(excinfo.value)

def test_invalid_date_range():
    """Verify start date must be before or equal to end date."""
    # start_date (2023-12-31) > end_date (2023-01-01)
    with pytest.raises(ValidationError) as excinfo:
        Settings(START_DATE="2023-12-31", END_DATE="2023-01-01")
    assert "START_DATE (2023-12-31) must be before or equal to END_DATE (2023-01-01)" in str(excinfo.value)

def test_bbox_parsing_from_string():
    """Verify string values from .env are correctly parsed into float lists."""
    # JSON-like string list
    settings = Settings(STUDY_REGION_BBOX="[76.6, 27.1, 78.4, 29.4]")
    assert settings.STUDY_REGION_BBOX == [76.6, 27.1, 78.4, 29.4]
    
    # Comma-separated string list
    settings_csv = Settings(STUDY_REGION_BBOX="76.6, 27.1, 78.4, 29.4")
    assert settings_csv.STUDY_REGION_BBOX == [76.6, 27.1, 78.4, 29.4]
