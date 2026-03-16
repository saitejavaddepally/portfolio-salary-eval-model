import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

DATA_PATH = "dataset/processed/model_ready_dataset.csv"

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)
df = df.fillna(0)

print("Dataset shape:", df.shape)

# -------------------------
# Split features and target
# -------------------------

X = df.drop("ConvertedCompYearly", axis=1)
y = df["ConvertedCompYearly"]

# -------------------------
# Train test split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# -------------------------
# Train baseline model
# -------------------------

model = LinearRegression()

model.fit(X_train, y_train)

# -------------------------
# Predict
# -------------------------

predictions = model.predict(X_test)

# -------------------------
# Evaluate error
# -------------------------

mae = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", mae)