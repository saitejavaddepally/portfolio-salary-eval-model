import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor

DATA_PATH = "dataset/processed/model_ready_dataset.csv"

print("Loading dataset...")

# -------------------------
# Load dataset
# -------------------------

df = pd.read_csv(DATA_PATH)

df = df.fillna(0)

print("Dataset shape:", df.shape)

# -------------------------
# Split features and target
# -------------------------

X = df.drop("ConvertedCompYearly", axis=1)

# log transform salary
y = np.log1p(df["ConvertedCompYearly"])

# -------------------------
# Train / Test split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# -------------------------
# XGBoost Model
# -------------------------

model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

print("Training XGBoost model...")

model.fit(X_train, y_train)

# -------------------------
# Predictions
# -------------------------

log_predictions = model.predict(X_test)

predictions = np.expm1(log_predictions)

y_test_actual = np.expm1(y_test)

# -------------------------
# Evaluate model
# -------------------------

mae = mean_absolute_error(y_test_actual, predictions)

print("\nXGBoost MAE:", mae)

# -------------------------
# Save model
# -------------------------

joblib.dump(model, "models/xgboost_salary_model.pkl")

print("\nModel saved to models/xgboost_salary_model.pkl")