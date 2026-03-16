"""
Salary Prediction Service.
"""
import numpy as np
from typing import Dict, Any

from app.models.salary_request import SalaryRequest
from app.core.model_loader import ModelLoader
from app.services.feature_encoder import FeatureEncoder
from app.services.currency_service import CurrencyService

class SalaryService:
    """Handles the business logic for calculating salary predictions."""

    @staticmethod
    def predict_salary(request: SalaryRequest) -> Dict[str, Any]:
        """
        1. Encodes application request to feature vector
        2. Retrieves ML model and runs inference
        3. Looks up currency conversion
        4. Calculates and formats final predictions
        """
        # Build feature vector
        feature_vector = FeatureEncoder.encode(request)

        # Get the XGBoost loaded model
        model = ModelLoader.get_model()

        # Predict (model returns log-transformed predictions)
        log_prediction = model.predict(feature_vector)[0]

        # Convert back from log scale to absolute value in USD
        usd_salary = np.expm1(log_prediction)

        # Resolve requested currency rate
        rate = CurrencyService.get_currency_rate(request.currency)

        # Apply exchange rate
        local_salary = usd_salary * rate

        return {
            "salary_usd": int(usd_salary),
            "salary_local": int(local_salary),
            "currency": request.currency.upper()
        }
