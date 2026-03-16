"""
Feature Encoder.
"""
import pandas as pd
from app.models.salary_request import SalaryRequest
from app.core.config import config

class FeatureEncoder:
    """Converts incoming API request model into a model-ready feature vector."""
    
    _feature_columns = None

    @classmethod
    def _load_columns(cls):
        """Lazy load and cache feature columns from dataset."""
        if cls._feature_columns is None:
            df = pd.read_csv(config.DATASET_PATH)
            # Exclude the target variable from columns
            if "ConvertedCompYearly" in df.columns:
                df = df.drop("ConvertedCompYearly", axis=1)
            cls._feature_columns = df.columns.tolist()

    @classmethod
    def encode(cls, request: SalaryRequest) -> pd.DataFrame:
        """
        Builds a single-row DataFrame matching the exact structure
        of the training dataset columns.
        """
        cls._load_columns()

        # Initialize all features to 0
        features = {col: 0 for col in cls._feature_columns}

        # 1. Years of experience
        if "YearsCodePro" in features:
            features["YearsCodePro"] = request.years_experience

        # 2. Country
        country_col = f"Country_{request.country}"
        if country_col in features:
            features[country_col] = 1

        # 3. Role / DevType
        role_col = f"DevType_{request.role}"
        if role_col in features:
            features[role_col] = 1

        # 4. Org Size
        org_col = f"OrgSize_{request.org_size}"
        if org_col in features:
            features[org_col] = 1

        # 5. Skills (Languages/Databases/Platforms)
        for skill in request.skills:
            if skill in features:
                features[skill] = 1

        # Construct dataframe ensuring columns align perfectly
        return pd.DataFrame([features])[cls._feature_columns]
