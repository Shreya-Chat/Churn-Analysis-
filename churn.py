import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# Load CSV
df = pd.read_csv("churn_dataset_synthetic.csv", parse_dates=False)

# Feature engineering (example)
feature_cols = ["age","tenure_months","monthly_charges","total_charges","num_complaints","avg_monthly_calls","paperless_billing"]
df_enc = pd.get_dummies(df[feature_cols + ["contract","payment_method","internet_service"]], drop_first=True)
X = df_enc
y = df["churn"]

# Train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:,1]
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(clf, "churn_rf_model.joblib")
