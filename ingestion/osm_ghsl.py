import logging
import os
import requests
import json
import zipfile
import io
from typing import Optional
import ee
import geopandas as gpd
from shapely.geometry import shape, Polygon, MultiPolygon
from config import settings
from ingestion.gee_auth import authenticate_and_initialize_gee

logger = logging.getLogger(__name__)

def fetch_ghsl_built_density(
    bbox: list,
    output_dir: str,
    scale: int = 100
) -> Optional[str]:
    """Fetches GHSL built-up density grid from GEE JRC/GHSL/P2023A/GHS_BUILT_S/2018.
    
    Returns:
        str: Path to the downloaded GeoTIFF file, or None if failed.
    """
    logger.info(f"Fetching GHSL built-up density for bbox {bbox}...")
    
    if not authenticate_and_initialize_gee():
        logger.error("Could not fetch GHSL: GEE authentication failed.")
        return None
        
    try:
        geom = ee.Geometry.BBox(*bbox)
        
        # Load GHSL built-up surface fraction image
        ghsl = ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2018").clip(geom)
        
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "ghsl_built_density.tif")
        
        # Fetch download URL
        url = ghsl.getDownloadURL({
            'scale': scale,
            'crs': 'EPSG:4326',
            'region': geom.toGeoJSONString(),
            'format': 'GEO_TIFF'
        })
        
        logger.info("Downloading GHSL GeoTIFF from Earth Engine...")
        response = requests.get(url, timeout=60)
        if response.status_code != 200:
            logger.error(f"Failed GHSL GEE download request (HTTP {response.status_code})")
            return None
            
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            for name in z.namelist():
                if name.endswith('.tif'):
                    with open(output_path, 'wb') as f:
                        f.write(z.read(name))
                    logger.info(f"Successfully saved GHSL built density to {output_path}")
                    return output_path
                    
        logger.error("Could not find GeoTIFF inside GHSL GEE ZIP response.")
        return None
        
    except Exception as e:
        logger.error(f"Failed to fetch GHSL built-up density: {e}")
        return None

def fetch_osm_buildings(
    bbox: list,
    output_dir: str
) -> Optional[str]:
    """Fetches building footprints from OpenStreetMap via Overpass API for the bounding box.
    
    Saves the output as a GeoJSON file containing building geometries.
    
    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat]
        output_dir: Directory where the output GeoJSON will be saved
        
    Returns:
        str: Path to the saved GeoJSON file, or None if failed.
    """
    logger.info(f"Fetching OSM building footprints for bbox {bbox} from Overpass API...")
    
    # Overpass bounding box format: (min_lat, min_lon, max_lat, max_lon)
    min_lon, min_lat, max_lon, max_lat = bbox
    
    overpass_url = "https://overpass-api.de/api/interpreter"
    
    # Query to fetch ways and relations tagged as building
    query = f"""
    [out:json][timeout:90];
    (
      way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["building"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out geom;
    """
    
    try:
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "osm_buildings.geojson")
        
        response = requests.post(overpass_url, data={"data": query}, timeout=90)
        if response.status_code != 200:
            logger.error(f"Overpass API returned status code {response.status_code}")
            return None
            
        data = response.json()
        
        features = []
        for element in data.get("elements", []):
            el_type = element.get("type")
            
            # Reconstruct geometry from nodes
            if el_type == "way" and "geometry" in element:
                coords = [(pt["lon"], pt["lat"]) for pt in element["geometry"]]
                if len(coords) >= 3:
                    # Close the polygon if it isn't closed
                    if coords[0] != coords[-1]:
                        coords.append(coords[0])
                    poly = Polygon(coords)
                    features.append({
                        "type": "Feature",
                        "geometry": poly.__geo_interface__,
                        "properties": element.get("tags", {})
                    })
            elif el_type == "relation" and "members" in element:
                # Basic parsing for multipolygons if present
                polygons = []
                for member in element["members"]:
                    if member.get("type") == "way" and "geometry" in member:
                        coords = [(pt["lon"], pt["lat"]) for pt in member["geometry"]]
                        if len(coords) >= 3:
                            if coords[0] != coords[-1]:
                                coords.append(coords[0])
                            polygons.append(Polygon(coords))
                if polygons:
                    multi_poly = MultiPolygon(polygons)
                    features.append({
                        "type": "Feature",
                        "geometry": multi_poly.__geo_interface__,
                        "properties": element.get("tags", {})
                    })
                    
        geojson = {
            "type": "FeatureCollection",
            "features": features
        }
        
        with open(output_path, "w") as f:
            json.dump(geojson, f)
            
        logger.info(f"Successfully saved {len(features)} OSM buildings to {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"Failed to fetch OSM buildings: {e}")
        return None
