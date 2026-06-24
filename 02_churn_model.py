import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, classification_report, 
                             confusion_matrix, roc_auc_score, recall_score,
                             f1_score, roc_curve, auc, classification_report)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
import shap

#cloading Data
conn = sqlite3.connect('churn_data.db')
df = pd.read_sql_query("SELECT * FROM customers", conn)
conn.close()

print("=" * 50)
print("CHURN PREDICTION MODEL - INDUSTRY LEVEL")
print("=" * 50)

# Feature Engineering
print("\n[Phase 1] - Feature Engineering")
print("-" * 50)

# 1. Create Interaction Features
df['high_cost_short_tenure'] = ((df['monthly_charges'] > 80) & (df['tenure_months'] < 12)).astype(int)
df['frustrated_customer'] = ((df['support_tickets'] > 2)).astype(int)
df['risky_contract'] = ((df['contract_length'] == 'month-to-month')).astype(int)

# 2. Create Derived Feautures
df['avg_monthly_per_month'] = df['total_charges'] / (df['tenure_months'] + 1)  # Avoid division by zero
df['support_per_month'] = df['support_tickets'] / (df['tenure_months'] + 1)
df['is_new_customer'] = (df['tenure_months'] < 6).astype(int)

# 3. Categorical Encoding
df['contract_encoded'] = pd.factorize(df['contract_length'])[0]
df['service_encoded'] = pd.factorize(df['internet_service'])[0]
df['payment_encoded'] = pd.factorize(df['payment_method'])[0]

features = ['tenure_months', 'monthly_charges', 'support_tickets', 'paperless_billing', 
            'contract_encoded', 'service_encoded', 'payment_encoded', 'high_cost_short_tenure',
            'frustrated_customer', 'risky_contract', 'avg_monthly_per_month', 'support_per_month',
            'is_new_customer']

X = df[features]
Y = df['churn']

print(f"Created {len(features)} features")
print(f"Churn Rate: {Y.mean():.2%} (imbalanced data)")

# Class Imbalance Handling
print("\n[Phase 2] - Handling Class Imbalance")
print("-" * 50)

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42, stratify = Y)

# SMOTE : Oversample minority Class (churn = 1)
smote = SMOTE(random_state = 42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"Before SMOTE - Churn: {y_train.sum()} | Retained: {(y_train==0).sum()}")
print(f"After SMOTE - Churn: {y_train_balanced.sum()} | Retained: {(y_train_balanced==0).sum()}")

# Feature Scaling
print("\n[Phase 3] - Feature Scaling")
print("-" * 50)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

print("Standardized Features for Better Model Performance")

# MODEL 1: Logistic Regression with Tuning
print("\n[Phase 4] - MODEL 1: Logistic Regression (Tuned)")
print("-" * 50)

# Grid Search for best Hyperparameters
param_grid_lr = {'C': [0.001, 0.01, 0.1, 1, 10], 'penalty': ['l2']}
grid_lr = GridSearchCV(LogisticRegression(max_iter=1000), param_grid_lr, cv=5, scoring='roc_auc')
grid_lr.fit(X_train_scaled, y_train_balanced)

print(f"Best parameters: {grid_lr.best_params_}")
print(f"Best CV Score: {grid_lr.best_score_:.4f}")

lr_pred = grid_lr.predict(X_test_scaled)
lr_pred_proba = grid_lr.predict_proba(X_test_scaled)[:, 1]

print(f"Test Accuracy:     {accuracy_score(y_test, lr_pred):.4f}")
print(f"Precision:         {precision_score(y_test, lr_pred):.4f}")
print(f"Recall:            {recall_score(y_test, lr_pred):.4f}")
print(f"F1 Score:          {f1_score(y_test, lr_pred):.4f}")
print(f"ROC-AUC:     {roc_auc_score(y_test, lr_pred):.4f}")

# Gradient Boosting
print("\n[PHASE 5] MODEL 2: Gradient Boosting (Tuned)")
print("-" * 50)

param_grid_gb = {
    'n_estimators': [50, 100],
    'learning_rate': [0.01, 0.1],
    'max_depth': [3, 5]
}

grid_gb = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid_gb, cv=5, scoring='roc_auc')
grid_gb.fit(X_train_scaled, y_train_balanced)

print(f"Best parameters: {grid_gb.best_params_}")
print(f"Best CV Score: {grid_gb.best_score_:.4f}")

gb_pred = grid_gb.predict(X_test_scaled)
gb_pred_proba = grid_gb.predict_proba(X_test_scaled)[:, 1]

print(f"Test Accuracy:     {accuracy_score(y_test, gb_pred):.4f}")
print(f"Precision:         {precision_score(y_test, gb_pred):.4f}")
print(f"Recall:            {recall_score(y_test, gb_pred):.4f}")
print(f"F1 Score:          {f1_score(y_test, gb_pred):.4f}")
print(f"ROC-AUC:     {roc_auc_score(y_test, gb_pred):.4f}")

# ROC Curve Comparison
print("\n[PHASE 6] ROC Curve Analysis")
print("-" * 50)

fpr_lr, tpr_lr , _ = roc_curve(y_test, lr_pred_proba)
fpr_gb, tpr_gb , _ = roc_curve(y_test, gb_pred_proba)

plt.figure(figsize=(10, 7))
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_score(y_test, lr_pred_proba):.3f})', linewidth=2)
plt.plot(fpr_gb, tpr_gb, label=f'Gradient Boosting (AUC = {roc_auc_score(y_test, gb_pred_proba):.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label = 'Random Classifier', linewidth=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve: Model Comparison', fontsize=16, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve_comparison.png', dpi=300)
print('Saved ROC Curve in ".png" format')

# Feature Importance
print("\n[PHASE 7] Feature Importance By SHAP Value")
print("-" * 50)

explainer = shap.TreeExplainer(grid_gb.best_estimator_)
shap_values = explainer.shap_values(X_test_scaled)

plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_test_scaled, feature_names=features, plot_type="bar",  show=False)
plt.tight_layout()
plt.savefig('shap_feature_importance.png', dpi=300)
print('Saved SHAP Feature Importance in ".png" format')

# Business Insights
print("\n[PHASE 8] Business Metrics and Insights")
print("-" * 50)

# Confusion Matrix
cm = confusion_matrix(y_test, gb_pred)
tn, fp, fn, tp = cm.ravel()

print(f"True Negatives (Correctly identified loyal):     {tn}")
print(f"False Positives (Wrongly predicted churn):       {fp}")
print(f"False Negatives (Missed churners):               {fn}")
print(f"True Positives (Correctly identified churners):  {tp}")

# Cost Analysis
retention_cost = 50         # Cost of losing a customer
lost_customer_value = 1000  #Expected Lifetime Value of a lost customer

missed_churn_cost = fn * lost_customer_value
retention_cost_total = tp * retention_cost
net_savings = missed_churn_cost - retention_cost_total

print(f"\nIf we target {tp} predicted churners for retention:")
print(f"  - Retention cost: ${retention_cost_total:,}")
print(f"  - Revenue saved (if successful): ${missed_churn_cost:,}")
print(f"  - Potential net savings: ${net_savings:,}")

# Predictions on Whole Dataset
print("\n[PHASE 9] Predictions on Entire Dataset")
print("-" * 50)

X_all_scaled = scaler.transform(X)
churn_probability = grid_gb.predict_proba(X_all_scaled)[:, 1]

df['churn_probability'] = churn_probability
df['predicted_churn'] = (churn_probability > 0.5).astype(int)

# High Risk Customer
high_risk = df[df['churn_probability'] > df['churn_probability'].quantile(0.8)].sort_values('churn_probability', ascending=False)

print(f"High Risk Customers (top 20% churn probability) : {len(high_risk)}")
print("\nTop 10 most at risk Customers: ")
print(high_risk[['customer_id', 'tenure_months', 'monthly_charges', 'support_tickets', 'contract_length', 'churn_probability']].head(10))
                 
# Save Preditions
high_risk.to_csv('high_risk_customers.csv', index=False)
print('Saved High Risk Customers in "high_risk_customers.csv"')

print("\n" + "-" * 50)
print("CHURN PREDICTION MODEL - INDUSTRY LEVEL")
print("-" * 50)