# Customer Churn Analysis & Prediction

## The Quest: The Exodus Prophecy

In the ancient halls of SaaS Corp, customers were vanishing mysteriously. Armed with SQL swords and Python shields, we uncovered the truth.

## Business Problem

31.86% of customers are churning. If we prevent just the top 310 at-risk customers from leaving, we save **$311,500**.

## Solution

Built a **Gradient Boosting model** that:

- Predicts churn probability for each customer
- Identifies top 20% at-risk customers
- Provides SHAP explanations (WHY they churn)

## Model Performance

| Metric | Score |
|--------|-------|

| ROC-AUC | 0.609 |
| Accuracy | 65.4% |
| Precision | 45.9% |
| Recall | 48.7% |

## Key Findings

**What Drives Churn:**

1. Month-to-month contracts (highest risk)
2. High monthly charges ($100+)
3. Short tenure (less than 6 months)
4. High support tickets (frustrated customers)

**Top 3 At-Risk Segments:**

- Month-to-month + $100+ charges = 55% churn rate
- New customers (0-12 months) = 44.7% churn rate
- High-spending customers ($80+) = 44.6% churn rate

## Files

- `02_churn_model.py` - Full pipeline (feature engineering → SHAP)
- `high_risk_customers.csv` - 2000 customers ranked by churn probability
- `roc_curve_comparison.png` - Model comparison
- `shap_feature_importance.png` - Feature importance via SHAP

## How to Run

```bash
python 02_churn_model.py
```

Generates:

- 2 visualizations (.png)
- 1 CSV with high-risk customers (for business action)

## Tech Stack

- **Data**: SQLite, Pandas
- **ML**: Scikit-learn, Imbalanced-learn (SMOTE)
- **Explainability**: SHAP (TreeExplainer)
- **Visualization**: Matplotlib, Seaborn

## Business Impact

If we target the 310 identified churners with $50 retention offers:

- **Retention cost**: $15,500
- **Revenue saved**: $327,000 (if 100% successful)
- **Net benefit**: $311,500

---

**Next: Create Tableau dashboard of high-risk customers for executives.**
