
import pandas as pd

# Load the original dataset
data = pd.read_csv("dataset/train.csv.csv")

# Check missing values before cleaning
print("Missing values before cleaning:")
print(data.isnull().sum())

# Fill missing categorical values with mode
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed"
]

for column in categorical_columns:
    data[column] = data[column].fillna(data[column].mode()[0])

# Fill missing numerical values with median
numerical_columns = [
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History"
]

for column in numerical_columns:
    data[column] = data[column].fillna(data[column].median())

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(data.isnull().sum())

# Save cleaned dataset
data.to_csv("dataset/cleaned_data.csv", index=False)

print("\nCleaned dataset saved successfully!")
