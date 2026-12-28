

import pandas as pd
import pickle
import os

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# 1. Load dataset
data = pd.read_csv("dataset/train.csv.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# 2. Separate features and target
X = data.drop(columns=["Loan_ID", "Loan_Status"])
y = data["Loan_Status"].map({"Y": 1, "N": 0})

if y.isnull().any():
    raise ValueError("Target contains missing or unexpected values.")

# 1 = Loan Approved
# 0 = Loan Not Approved


# 3. Identify columns
categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
    "Credit_History"
]

numerical_columns = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term"
]


# 4. Create preprocessing pipeline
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


# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# 6. Create complete machine learning pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])


# 7. Define model settings for GridSearchCV
parameter_grids = [

    {
        "classifier": [LogisticRegression(max_iter=2000)],
        "classifier__C": [0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"]
    },

    {
        "classifier": [DecisionTreeClassifier(random_state=42)],
        "classifier__max_depth": [3, 5, 10, None],
        "classifier__min_samples_leaf": [1, 2, 5],
        "classifier__class_weight": [None, "balanced"]
    },

    {
        "classifier": [
            RandomForestClassifier(random_state=42)
        ],
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_leaf": [1, 2, 5],
        "classifier__class_weight": [None, "balanced"]
    }
]


# 8. Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 9. Hyperparameter tuning
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter_grids,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("\nStarting model training and hyperparameter tuning...")

grid_search.fit(X_train, y_train)


# 10. Display best model
best_model = grid_search.best_estimator_

print("\n========== BEST MODEL ==========")
print("Best Model:", best_model.named_steps["classifier"])
print("Best Cross-Validation F1:", round(grid_search.best_score_, 4))
print("Best Parameters:")
print(grid_search.best_params_)


# 11. Final testing on unseen test data
predictions = best_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

print("\n========== FINAL TEST RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Approved", "Approved"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

if hasattr(best_model, "predict_proba"):
    probabilities = best_model.predict_proba(X_test)[:, 1]
    print(
        "\nROC-AUC:",
        round(roc_auc_score(y_test, probabilities), 4)
    )


# 12. Save best complete pipeline
os.makedirs("models", exist_ok=True)

with open("models/loan_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nBest complete model saved successfully!")
print("Location: models/loan_model.pkl")
