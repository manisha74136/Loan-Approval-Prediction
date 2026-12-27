
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_data.csv")

# Set graph style
sns.set_style("whitegrid")

# Create graphs folder
import os
os.makedirs("graphs", exist_ok=True)


# GRAPH 1: Loan Approval Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status (Y = Approved, N = Not Approved)")
plt.ylabel("Number of Applicants")
plt.savefig("graphs/graph1_loan_status.png")
plt.show()


# GRAPH 2: Gender Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=data, x="Gender")
plt.title("Applicant Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Applicants")
plt.savefig("graphs/graph2_gender.png")
plt.show()


# GRAPH 3: Education vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Education", hue="Loan_Status")
plt.title("Education vs Loan Approval")
plt.xlabel("Education")
plt.ylabel("Number of Applicants")
plt.savefig("graphs/graph3_education.png")
plt.show()


# GRAPH 4: Applicant Income Distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=data, x="ApplicantIncome", bins=30, kde=True)
plt.title("Applicant Income Distribution")
plt.xlabel("Applicant Income")
plt.ylabel("Frequency")
plt.savefig("graphs/graph4_income.png")
plt.show()


# GRAPH 5: Credit History vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Credit_History", hue="Loan_Status")
plt.title("Credit History vs Loan Approval")
plt.xlabel("Credit History")
plt.ylabel("Number of Applicants")
plt.savefig("graphs/graph5_credit_history.png")
plt.show()


# GRAPH 6: Property Area vs Loan Approval
plt.figure(figsize=(7, 4))
sns.countplot(data=data, x="Property_Area", hue="Loan_Status")
plt.title("Property Area vs Loan Approval")
plt.xlabel("Property Area")
plt.ylabel("Number of Applicants")
plt.savefig("graphs/graph6_property_area.png")
plt.show()


print("All EDA graphs created successfully!")
print("EDA program reached the end!")