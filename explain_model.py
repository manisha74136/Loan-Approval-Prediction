
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split

# 1. Load dataset
data = pd.read_csv("dataset/train.csv.csv")

X = data.drop(columns=["Loan_ID", "Loan_Status"])
y = data["Loan_Status"].map({"Y": 1, "N": 0})

# 2. Recreate training and testing split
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

# 4. Select a small background dataset
background = X_train.sample(
    n=min(40, len(X_train)),
    random_state=42
)

# Select test records to explain
samples = X_test.sample(
    n=min(40, len(X_test)),
    random_state=42
)

# 5. Create SHAP explainer
print("Creating SHAP explainer...")

explainer = shap.Explainer(
    model.predict_proba,
    background,
    algorithm="permutation"
)

# 6. Calculate SHAP values
print("Calculating SHAP values...")

shap_values = explainer(
    samples,
    max_evals=2 * X.shape[1] + 1
)

# 7. Select approved-loan probability explanations
approved_values = shap_values[:, :, 1]

# 8. Create graphs folder
os.makedirs("graphs", exist_ok=True)

# 9. SHAP summary plot
plt.figure()
shap.plots.beeswarm(
    approved_values,
    show=False
)
plt.title("SHAP Feature Impact - Loan Approval")
plt.tight_layout()
plt.savefig(
    "graphs/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# 10. SHAP feature importance plot
plt.figure()
shap.plots.bar(
    approved_values,
    show=False
)
plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig(
    "graphs/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP ANALYSIS COMPLETED!")
print("Two SHAP graphs saved in the graphs folder.")
