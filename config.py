import sys
from pathlib import Path
from pydantic import field_validator, ValidationInfo
from pydantic_settings import BaseSettings, SettingsConfigDict
from logger import app_logger as logger

# Define the base directory of the project
BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    """
    Configuration settings for the application.
    Paths are validated to ensure model files exist.
    """
    model_config = SettingsConfigDict(
        env_file= BASE_DIR / '.env', 
        env_file_encoding='utf-8', 
        extra='ignore'
    )

    # Base directory
    BASE_DIR: Path = BASE_DIR
    
    # Paths
    MODEL_PATH: Path = BASE_DIR / "piper_wolof/model.onnx"
    CONFIG_PATH: Path = BASE_DIR / "piper_wolof/model.onnx.json"
    
    # Worker configuration
    NUM_WORKERS: int = 26
    NUM_CPUS_PER_WORKER: float = 1.0
    NUM_GPUS_PER_WORKER: float = 0.0769 # Approx 1/13, allowing 13 workers per GPU
    
    # API server configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    UVICORN_WORKERS: int = 1

    @field_validator('MODEL_PATH', 'CONFIG_PATH')
    @classmethod
    def validate_path(cls, v: Path, info: ValidationInfo) -> Path:
        """Validate that the path exists."""
        if not v.exists():
            error_msg = f"Configuration error: Path for '{info.field_name}' does not exist: {v}"
            logger.critical(error_msg)
            sys.exit(1)  # Stop the application
        return v

try:
    settings = Settings()
except Exception as e:
    # This will catch validation errors from Pydantic and log them.
    logger.critical(f"Failed to initialize settings: {e}")
    sys.exit(1)
