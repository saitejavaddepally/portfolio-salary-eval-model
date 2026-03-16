import pandas as pd

RAW_DATA = "dataset/raw/survey_results_public.csv"
CLEAN_DATA = "dataset/processed/clean_salary_dataset.csv"

# columns we care about
columns = [
    "YearsCodePro",
    "DevType",
    "Country",
    "OrgSize",
    "LanguageHaveWorkedWith",
    "DatabaseHaveWorkedWith",
    "PlatformHaveWorkedWith",
    "ConvertedCompYearly"
]

print("Loading dataset...")

df = pd.read_csv(RAW_DATA, usecols=columns)

print("Original shape:", df.shape)

# remove rows without salary
df = df.dropna(subset=["ConvertedCompYearly"])

print("After removing missing salaries:", df.shape)

df.to_csv(CLEAN_DATA, index=False)

print("Clean dataset saved.")