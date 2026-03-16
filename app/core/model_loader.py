"""
Model Loader to handle cached loading of the ML model.
"""
import joblib
from app.core.config import config

class ModelLoader:
    """Loads and caches the XGBoost model."""
    _model = None

    @classmethod
    def get_model(cls):
        """Loads model into memory once and returns it for subsequent calls."""
        if cls._model is None:
            try:
                cls._model = joblib.load(config.MODEL_PATH)
            except Exception as e:
                # Log the error; raise or handle it based on requirements
                print(f"Failed to load model from {config.MODEL_PATH}: {e}")
                raise
        return cls._model
