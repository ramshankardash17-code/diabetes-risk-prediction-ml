# Diabetes Risk Prediction Using Machine Learning
# Dataset: Pima Indians Diabetes Dataset (diabetes.csv)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# -----------------------------
# 1. Load Dataset
# -----------------------------
# Put diabetes.csv in the same folder as this Python file.
df = pd.read_csv("diabetes.csv")

print("Dataset Shape:", df.shape)
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

# -----------------------------
# 2. Data Preprocessing
# -----------------------------
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# In this dataset, zero values in these columns represent missing measurements.
zero_missing_cols = [
    "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI"
]

for col in zero_missing_cols:
    if col in X.columns:
        X[col] = X[col].replace(0, np.nan)

# Replace missing values with median
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# -----------------------------
# 3. Exploratory Data Analysis
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
plt.ylabel("Number of Patients")
plt.show()

plt.figure(figsize=(10, 7))
corr = pd.concat([X, y], axis=1).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

plt.figure(figsize=(7, 5))
sns.boxplot(x=y, y=X["Glucose"])
plt.title("Glucose Level vs Diabetes Outcome")
plt.xlabel("Outcome")
plt.ylabel("Glucose")
plt.show()

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 5. Train Models
# -----------------------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42)
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    results[name] = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-Score": f1_score(y_test, predictions, zero_division=0)
    }

    trained_models[name] = model

# -----------------------------
# 6. Model Comparison
# -----------------------------
results_df = pd.DataFrame(results).T
print("\nModel Performance:")
print(results_df.round(4))

results_df.plot(kind="bar", figsize=(10, 6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# Select best model using F1-score
best_model_name = results_df["F1-Score"].idxmax()
best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# -----------------------------
# 7. Confusion Matrix
# -----------------------------
best_predictions = best_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Diabetes"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.show()

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_predictions,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

# -----------------------------
# 8. Predict a New Patient
# -----------------------------
new_patient = pd.DataFrame([{
    "Pregnancies": 2,
    "Glucose": 130,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 100,
    "BMI": 30.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 35
}])

new_patient = new_patient[X.columns]
new_patient = pd.DataFrame(
    imputer.transform(new_patient),
    columns=X.columns
)

new_patient_scaled = scaler.transform(new_patient)

prediction = best_model.predict(new_patient_scaled)[0]

print("\nNew Patient Prediction:")
if prediction == 1:
    print("Result: Higher diabetes risk")
else:
    print("Result: Lower diabetes risk")

if hasattr(best_model, "predict_proba"):
    probability = best_model.predict_proba(new_patient_scaled)[0][1]
    print(f"Estimated probability: {probability * 100:.2f}%")

print("\nProject completed successfully.")
print("Note: This is an educational ML project, not a medical diagnostic tool.")
