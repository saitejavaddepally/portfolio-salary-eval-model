import pandas as pd

INPUT_PATH = "dataset/processed/clean_salary_dataset.csv"
OUTPUT_PATH = "dataset/processed/model_ready_dataset.csv"

df = pd.read_csv(INPUT_PATH)

print("Original shape:", df.shape)

# -----------------------------
# Clean YearsCodePro
# -----------------------------

def clean_experience(x):
    if x == "Less than 1 year":
        return 0
    if x == "More than 50 years":
        return 50
    return float(x)

df["YearsCodePro"] = df["YearsCodePro"].apply(clean_experience)

# -----------------------------
# Split multi-value columns
# -----------------------------

df["LanguageHaveWorkedWith"] = df["LanguageHaveWorkedWith"].fillna("")
df["DatabaseHaveWorkedWith"] = df["DatabaseHaveWorkedWith"].fillna("")
df["PlatformHaveWorkedWith"] = df["PlatformHaveWorkedWith"].fillna("")

# Convert languages into dummy variables
languages = df["LanguageHaveWorkedWith"].str.get_dummies(";")
databases = df["DatabaseHaveWorkedWith"].str.get_dummies(";")
platforms = df["PlatformHaveWorkedWith"].str.get_dummies(";")

# Encode categorical columns
categorical = pd.get_dummies(
    df[["DevType", "OrgSize", "Country"]]
)

# Final feature set
X = pd.concat(
    [
        df[["YearsCodePro"]],
        categorical,
        languages,
        databases,
        platforms
    ],
    axis=1
)

# Target variable
y = df["ConvertedCompYearly"]

# Combine
dataset = pd.concat([X, y], axis=1)

print("Final dataset shape:", dataset.shape)

dataset.to_csv(OUTPUT_PATH, index=False)

print("Model-ready dataset saved.")