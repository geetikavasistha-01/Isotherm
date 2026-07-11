# Optimizing Urban Heat Mitigation and Cooling Strategies via AI/ML

Optimizing Urban Heat Mitigation and Cooling Strategies via AI/ML is a Geospatial, Physics-Informed AI/ML system that identifies urban heat stress hotspots, quantifies the drivers of urban heating, models Land Surface Temperature (LST) dynamics using a physics-informed machine learning approach, and simulates and optimizes cooling interventions (such as urban greening, cool roofs, albedo changes, and water bodies). By combining satellite remote sensing, meteorological reanalysis data, urban form data, and physics-informed machine learning, the system provides municipal planners with a data-driven, quantitative, and scenario-testable tool to prioritize where and what type of cooling interventions will yield the greatest temperature reduction per unit cost or area.

## Directory Structure
- `ingestion/` - Data ingestion module (Landsat, Sentinel-2, ERA5, OSM, GHSL)
- `processing/` - Raster alignment, resampling, grid projection
- `driver_analysis/` - Driver/attribution analysis (XGBoost, SHAP)
- `modeling/` - Physics-informed deep learning model (CNN-LSTM + SEB constraints)
- `simulation/` - Feature perturbation scenario engine & constrained optimizer
- `api/` - FastAPI backend service
- `dashboard/` - Streamlit interactive web application
- `docker/` - Dockerfiles and deployment configurations
- `docs/` - Requirements (PRD), architecture, and design documents
- `tests/` - Unit and integration tests

## Getting Started
*(This section will be detailed with environment setup and execution instructions in subsequent steps.)*
