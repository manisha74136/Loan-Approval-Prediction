

import pandas as pd

# 1. Load original dataset
data = pd.read_csv("dataset/train.csv.csv")

print("=" * 50)
print("LOAN DATA CLEANING")
print("=" * 50)

# 2. Check missing values
print("\nMissing values before cleaning:")
print(data.isnull().sum())

# 3. Fill categorical missing values using mode
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Credit_History"
]

for column in categorical_columns:
    if data[column].isnull().sum() > 0:
        data[column] = data[column].fillna(
            data[column].mode()[0]
        )

# 4. Fill numerical missing values using median
numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term"
]

for column in numerical_columns:
    if data[column].isnull().sum() > 0:
        data[column] = data[column].fillna(
            data[column].median()
        )

# 5. Check missing values after cleaning
print("\nMissing values after cleaning:")
print(data.isnull().sum())

# 6. Save cleaned dataset
data.to_csv("dataset/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
