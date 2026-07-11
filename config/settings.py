import datetime
from typing import List, Optional
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # General Settings
    DATA_DIR: str = "data"
    LOG_LEVEL: str = "INFO"

    # Study Region Configurations
    # Default is the wider Delhi-NCR bounding box [min_lon, min_lat, max_lon, max_lat]
    STUDY_REGION_BBOX: List[float] = [76.5, 27.0, 78.5, 29.5]
    START_DATE: str = "2023-01-01"
    END_DATE: str = "2023-12-31"

    # Google Earth Engine Credentials
    GEE_PROJECT_ID: Optional[str] = None
    GEE_KEY_FILE: Optional[str] = None

    # ERA5 (Copernicus CDS) Credentials
    CDSAPI_URL: Optional[str] = "https://cds.climate.copernicus.eu/api/v2"
    CDSAPI_KEY: Optional[str] = None

    # CPCB API Credentials
    CPCB_API_KEY: Optional[str] = None

    @field_validator("STUDY_REGION_BBOX", mode="before")
    @classmethod
    def parse_bbox(cls, v):
        if isinstance(v, str):
            import json
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                # Handle comma separated string fallback if JSON parsing fails
                try:
                    v = [float(x.strip()) for x in v.strip("[]()").split(",")]
                except ValueError:
                    raise ValueError(f"Could not parse STUDY_REGION_BBOX string: {v}")
        return v

    @field_validator("STUDY_REGION_BBOX")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        if len(v) != 4:
            raise ValueError("STUDY_REGION_BBOX must contain exactly 4 float values: [min_lon, min_lat, max_lon, max_lat]")
        
        min_lon, min_lat, max_lon, max_lat = v
        
        if min_lon >= max_lon:
            raise ValueError(f"min_lon ({min_lon}) must be less than max_lon ({max_lon})")
        if min_lat >= max_lat:
            raise ValueError(f"min_lat ({min_lat}) must be less than max_lat ({max_lat})")
            
        # Geographic range validation
        if not (-180.0 <= min_lon <= 180.0) or not (-180.0 <= max_lon <= 180.0):
            raise ValueError("Longitude must be between -180.0 and 180.0")
        if not (-90.0 <= min_lat <= 90.0) or not (-90.0 <= max_lat <= 90.0):
            raise ValueError("Latitude must be between -90.0 and 90.0")
            
        return v

    @field_validator("START_DATE", "END_DATE")
    @classmethod
    def validate_date_format(cls, v: str) -> str:
        try:
            datetime.date.fromisoformat(v)
        except ValueError:
            raise ValueError(f"Date '{v}' is not in YYYY-MM-DD format")
        return v

    @model_validator(mode="after")
    def validate_date_range(self) -> "Settings":
        start_str = self.START_DATE
        end_str = self.END_DATE
        
        start = datetime.date.fromisoformat(start_str)
        end = datetime.date.fromisoformat(end_str)
        
        if start > end:
            raise ValueError(f"START_DATE ({start_str}) must be before or equal to END_DATE ({end_str})")
            
        return self
