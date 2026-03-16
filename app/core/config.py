"""
Application Configuration.
"""
import os

class Config:
    """Core configuration variables."""
    # Defaults align with original structure
    MODEL_PATH = os.getenv("MODEL_PATH", "models/xgboost_salary_model.pkl")
    DATASET_PATH = os.getenv("DATASET_PATH", "dataset/processed/model_ready_dataset.csv")

config = Config()
