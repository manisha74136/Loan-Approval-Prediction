
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
data = pd.read_csv("dataset/train.csv.csv")

X = data.drop(columns=["Loan_ID", "Loan_Status"])
y = data["Loan_Status"].map({"Y": 1, "N": 0})

# 2. Create the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Load trained model
with open("models/loan_model.pkl", "rb") as file:
    model = pickle.load(file)

# 4. Generate predictions
predictions = model.predict(X_test)

# 5. Prepare fairness analysis data
results = X_test[["Gender"]].copy()
results["Actual"] = y_test.values
results["Predicted"] = predictions

results["Gender"] = results["Gender"].fillna("Missing")

# 6. Calculate metrics for each group
fairness_results = []

for group in results["Gender"].unique():

    group_data = results[results["Gender"] == group]

    actual = group_data["Actual"]
    predicted = group_data["Predicted"]

    fairness_results.append({
        "Gender": group,
        "Sample Count": len(group_data),
        "Approval Prediction Rate": round(predicted.mean(), 3),
        "Accuracy": round(
            accuracy_score(actual, predicted), 3
        ),
        "Precision": round(
            precision_score(actual, predicted, zero_division=0), 3
        ),
        "Recall": round(
            recall_score(actual, predicted, zero_division=0), 3
        ),
        "F1 Score": round(
            f1_score(actual, predicted, zero_division=0), 3
        )
    })

# 7. Display results
fairness_df = pd.DataFrame(fairness_results)

print("\n========== FAIRNESS AUDIT ==========")
print(fairness_df.to_string(index=False))

# 8. Save results
os.makedirs("reports", exist_ok=True)

fairness_df.to_csv(
    "reports/fairness_audit.csv",
    index=False
)

print("\nFairness audit completed!")
print("Results saved in reports/fairness_audit.csv")

print(
    "\nNote: These are descriptive group comparisons, "
    "not proof of discrimination or fairness."
)
