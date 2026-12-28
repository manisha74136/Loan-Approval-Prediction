
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    classification_report
)

# Load dataset
data = pd.read_csv("dataset/train.csv.csv")

X = data.drop(columns=["Loan_ID", "Loan_Status"])
y = data["Loan_Status"].map({"Y": 1, "N": 0})

# Use the same split as model training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
with open("models/loan_model.pkl", "rb") as file:
    model = pickle.load(file)

# Generate predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Approved", "Approved"],
    zero_division=0
))

# Create graphs folder
import os
os.makedirs("graphs", exist_ok=True)

# 1. Confusion Matrix
cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Approved", "Approved"]
)

disp.plot(cmap="Blues")
plt.title("Loan Approval - Confusion Matrix")
plt.tight_layout()
plt.savefig("graphs/confusion_matrix.png", dpi=300)
plt.close()

# 2. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, probabilities)
roc_auc = roc_auc_score(y_test, probabilities)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/roc_curve.png", dpi=300)
plt.close()

# 3. Precision-Recall Curve
precision, recall, thresholds = precision_recall_curve(
    y_test, probabilities
)

ap = average_precision_score(y_test, probabilities)

plt.figure(figsize=(7, 5))
plt.plot(recall, precision, label=f"Average Precision = {ap:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.tight_layout()
plt.savefig("graphs/precision_recall_curve.png", dpi=300)
plt.close()

print("\nEvaluation graphs saved successfully!")
print("Check the graphs folder.")
