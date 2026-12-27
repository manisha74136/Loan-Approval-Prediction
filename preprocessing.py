
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_data.csv")

# Remove Loan_ID because it is only an identifier
data = data.drop("Loan_ID", axis=1)

# Separate input features and target
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# Convert categorical columns into numbers
X = pd.get_dummies(X, drop_first=True)

# Convert target values Y and N into 1 and 0
y = y.map({"Y": 1, "N": 0})

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display results
print("Preprocessing completed successfully!")

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nFeature Columns:")
print(X.columns.tolist())

# Save processed datasets
X_train.to_csv("dataset/X_train.csv", index=False)
X_test.to_csv("dataset/X_test.csv", index=False)
y_train.to_csv("dataset/y_train.csv", index=False)
y_test.to_csv("dataset/y_test.csv", index=False)

print("\nProcessed datasets saved successfully!")
print("Preprocessing program reached the end!")