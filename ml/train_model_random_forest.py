import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATA_PATH = "dataset/processed/model_ready_dataset.csv"

print("Loading dataset...")

# -------------------------
# Load dataset
# -------------------------

df = pd.read_csv(DATA_PATH)

# Replace missing values
df = df.fillna(0)

print("Dataset shape:", df.shape)

# -------------------------
# Split features and target
# -------------------------

X = df.drop("ConvertedCompYearly", axis=1)

# Log transform salary
y = np.log1p(df["ConvertedCompYearly"])

# -------------------------
# Train test split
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
# Random Forest Model
# -------------------------

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest model...")

rf_model.fit(X_train, y_train)

# -------------------------
# Predictions
# -------------------------

log_predictions = rf_model.predict(X_test)

# Convert back from log scale
predictions = np.expm1(log_predictions)

y_test_actual = np.expm1(y_test)

# -------------------------
# Evaluate model
# -------------------------

rf_mae = mean_absolute_error(y_test_actual, predictions)

print("\nRandom Forest MAE:", rf_mae)

# -------------------------
# Feature Importance
# -------------------------

feature_importances = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": feature_importances
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 30 Important Features:")
print(importance_df.head(30))