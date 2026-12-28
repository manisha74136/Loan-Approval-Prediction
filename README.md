
# Loan Approval Prediction Using Machine Learning

## Project Overview

This project uses machine learning classification algorithms to predict loan approval outcomes based on applicant information.

The project includes data preprocessing, exploratory data analysis, model comparison, hyperparameter tuning, model evaluation, explainable AI using SHAP, fairness analysis, and an interactive Streamlit dashboard.

**This is an educational machine learning project and is not intended for real-world lending decisions.**

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- SHAP
- Streamlit
- Pickle

## Machine Learning Workflow

1. Dataset exploration and quality auditing.
2. Missing-value handling and data preprocessing.
3. Exploratory Data Analysis (EDA).
4. Categorical feature encoding.
5. Training and testing data separation.
6. Model comparison using:
   - Logistic Regression
   - Decision Tree
   - Random Forest
7. Hyperparameter tuning using GridSearchCV.
8. Stratified 5-fold cross-validation.
9. Model evaluation using accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC.
10. Model interpretation using SHAP.
11. Group-level performance analysis.
12. Interactive prediction using Streamlit.

## Project Features

### 1. Data Analysis
- Missing-value analysis.
- Duplicate record checking.
- Numerical and categorical analysis.
- Loan approval distribution visualisation.

### 2. Model Training
- Multiple classification algorithms.
- Cross-validation.
- Hyperparameter optimisation.
- Complete preprocessing and model pipeline.

### 3. Model Evaluation
- Confusion matrix.
- Classification report.
- ROC curve.
- Precision-recall curve.

### 4. Explainable AI
SHAP is used to investigate how input features influence the model's predicted loan approval probability.

### 5. Fairness Analysis
The project compares prediction rates and performance metrics across gender groups. These comparisons are exploratory and do not establish whether a model is fair or discriminatory.

### 6. Interactive Dashboard
Users can enter applicant information and view:
- Predicted loan outcome.
- Model-estimated approval probability.
- SHAP feature importance visualisation.

## Project Structure

```text
Loan-Approval-Prediction/
│
├── dataset/
├── graphs/
├── models/
├── reports/
│
├── app.py
├── train_model.py
├── evaluate_model.py
├── explain_model.py
├── fairness_audit.py
├── audit_data.py
├── clean_data.py
├── eda.py
├── preprocessing.py
├── explore_data.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate into the project

```bash
cd Loan-Approval-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Place the permitted loan prediction dataset at:

```text
dataset/train.csv
```

The dataset is not included in this repository. Obtain it from its original source and follow its licence.

### 7. Train the model

```bash
python train_model.py
```

### 8. Run model evaluation

```bash
python evaluate_model.py
```

### 9. Generate SHAP explanations

```bash
python explain_model.py
```

### 10. Run fairness analysis

```bash
python fairness_audit.py
```

### 11. Launch the Streamlit application

```bash
streamlit run app.py
```

The trained model file must be available at `models/loan_model.pkl` before launching the application.

## Model Evaluation

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Actual evaluation results:** Add the metrics produced by your final training run here.

## Future Improvements

- More extensive hyperparameter optimisation.
- Additional model interpretation techniques.
- More comprehensive fairness and subgroup analysis.
- Improved probability calibration.
- Testing on larger and more representative datasets.

## Author

B.Tech Mechanical Engineering Student  
MIT World Peace University, Pune

## Disclaimer

This project is developed for educational and portfolio purposes. Predictions should not be treated as financial advice, creditworthiness assessments, or actual loan approval decisions.