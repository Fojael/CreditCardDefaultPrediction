# ======================================================
# CREDIT CARD DEFAULT PREDICTION - VS CODE VERSION
# CodeAlpha Internship - Task 1
# ======================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import roc_curve, confusion_matrix

# ------------------------------------------------------
# Step 1: Load Dataset
# ------------------------------------------------------

print("Loading dataset...")
df = pd.read_csv("UCI_Credit_Card.csv")

# Drop ID column if exists
if "ID" in df.columns:
    df.drop("ID", axis=1, inplace=True)

print("Dataset Shape:", df.shape)

# ------------------------------------------------------
# Step 2: Define Features & Target
# ------------------------------------------------------

X = df.drop("default.payment.next.month", axis=1)
y = df["default.payment.next.month"]

# ------------------------------------------------------
# Step 3: Train-Test Split
# ------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------
# Step 4: Scaling (For Logistic Regression)
# ------------------------------------------------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------
# Step 5: Initialize Models
# ------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced")
}

results = {}

# ------------------------------------------------------
# Step 6: Train & Evaluate Models
# ------------------------------------------------------

for name, model in models.items():

    print("\n===================================")
    print(f"Training {name}...")
    print("===================================")

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    auc = roc_auc_score(y_test, y_prob)
    print("ROC-AUC Score:", auc)

    results[name] = y_prob

# ------------------------------------------------------
# Step 7: ROC Curve Comparison
# ------------------------------------------------------

plt.figure(figsize=(8, 6))

for name in results:
    fpr, tpr, _ = roc_curve(y_test, results[name])
    plt.plot(fpr, tpr, label=name)

plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------
# Step 8: Confusion Matrix (Random Forest)
# ------------------------------------------------------

rf = RandomForestClassifier(n_estimators=200, class_weight="balanced")
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ------------------------------------------------------
# Step 9: Feature Importance
# ------------------------------------------------------

importances = rf.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(feat_df.head(10))

plt.figure(figsize=(8, 6))
sns.barplot(x="Importance", y="Feature", data=feat_df.head(10))
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()

print("\nModel training completed successfully!")