
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# 1. Load original dataset
data = pd.read_csv("dataset/train.csv.csv")

# 2. Separate features and target
X = data.drop(columns=["Loan_ID", "Loan_Status"])
y = data["Loan_Status"].map({"Y": 1, "N": 0})

# 3. Identify categorical and numerical columns
categorical_columns = [
    "Gender", "Married", "Dependents",
    "Education", "Self_Employed", "Property_Area"
]

numerical_columns = [
    "ApplicantIncome", "CoapplicantIncome",
    "LoanAmount", "Loan_Amount_Term", "Credit_History"
]

# 4. Create preprocessing pipelines
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

preprocessor = ColumnTransformer([
    ("categorical", categorical_pipeline, categorical_columns),
    ("numerical", numerical_pipeline, numerical_columns)
])

# 5. Split data BEFORE fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Compare machine learning algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

best_model = None
best_f1 = -1
best_name = ""

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_name = name

# 7. Save the complete pipeline
os.makedirs("models", exist_ok=True)

with open("models/loan_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nBest Model:", best_name)
print("Best F1 Score:", round(best_f1, 4))
print("Complete model pipeline saved successfully!")
