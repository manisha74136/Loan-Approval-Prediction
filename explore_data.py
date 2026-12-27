import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/train.csv.csv")

# Display first five rows
print(data.head())
# Display dataset dimensions
print("Dataset Shape:")
print(data.shape)

# Display column names
print("Column Names:")
print(data.columns)

# Display dataset information
print("Dataset Information:")
print(data.info())

# Check missing values
print("Missing Values:")
print(data.isnull().sum())

print("\nMissing Values in Each Column:")
print(data.isnull().sum())


print("\nDuplicate Rows:")
print(data.duplicated().sum())


print("\nLoan Status Distribution:")
print(data["Loan_Status"].value_counts())

print("\nLoan Status Percentage:")
print(data["Loan_Status"].value_counts(normalize=True) * 100)

                             