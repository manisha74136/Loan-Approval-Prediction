
import pandas as pd

# Load original dataset
data = pd.read_csv("dataset/train.csv.csv")

print("=" * 50)
print("LOAN DATASET QUALITY AUDIT")
print("=" * 50)

# 1. Dataset dimensions
print("\n1. DATASET SHAPE")
print(data.shape)

# 2. Column information
print("\n2. DATASET INFORMATION")
data.info()

# 3. Missing values
print("\n3. MISSING VALUES")
print(data.isnull().sum())

# 4. Duplicate records
print("\n4. DUPLICATE ROWS")
print(data.duplicated().sum())

# 5. Target distribution
print("\n5. LOAN STATUS DISTRIBUTION")
print(data["Loan_Status"].value_counts())

print("\nLoan Status Percentage:")
print(data["Loan_Status"].value_counts(normalize=True) * 100)

# 6. Categorical unique values
categorical_columns = [
    "Gender", "Married", "Dependents",
    "Education", "Self_Employed",
    "Property_Area", "Loan_Status"
]

print("\n6. CATEGORICAL VALUES")

for column in categorical_columns:
    print(f"\n{column}:")
    print(data[column].value_counts(dropna=False))

# 7. Numerical summary
print("\n7. NUMERICAL SUMMARY")
print(data.describe())

# 8. Check unusual numerical values
numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term"
]

print("\n8. NEGATIVE NUMERICAL VALUES")

for column in numerical_columns:
    print(column, ":", (data[column] < 0).sum())

print("\nDATA AUDIT COMPLETED!")
