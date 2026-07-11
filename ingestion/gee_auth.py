import logging
import ee
from config import settings

logger = logging.getLogger(__name__)

def authenticate_and_initialize_gee() -> bool:
    """Authenticates and initializes the Google Earth Engine (ee) API.
    
    Uses GEE_KEY_FILE if specified, otherwise falls back to default credentials.
    
    Returns:
        bool: True if initialization was successful, False otherwise.
    """
    try:
        if settings.GEE_KEY_FILE:
            logger.info(f"Authenticating to Earth Engine with service account key: {settings.GEE_KEY_FILE}")
            credentials = ee.ServiceAccountCredentials(
                email=None,  # Handled automatically from service account json
                key_data=settings.GEE_KEY_FILE,
                project=settings.GEE_PROJECT_ID
            )
            ee.Initialize(credentials=credentials, project=settings.GEE_PROJECT_ID)
            logger.info("Earth Engine successfully initialized via Service Account Key.")
            return True
        else:
            logger.info("Initializing Earth Engine with default credentials...")
            ee.Initialize(project=settings.GEE_PROJECT_ID)
            logger.info("Earth Engine successfully initialized via Default Credentials.")
            return True
    except Exception as e:
        logger.error(f"Failed to initialize Earth Engine API: {e}")
        return False
