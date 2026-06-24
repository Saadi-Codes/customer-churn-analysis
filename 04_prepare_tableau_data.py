import sqlite3
import pandas as pd

# Load Data
conn = sqlite3.connect('churn_data.db')
df = pd.read_sql_query("SELECT * FROM customers", conn)
conn.close()

# Load Churn Data
high_risk = pd.read_csv('high_risk_customers.csv')

# Prepare Summary Metrics
summary = {
    'Total Customers' : [len(df)],
    'Total Churned' : [df['churn'].sum()],
    'Churn Rate' : [df['churn'].mean() * 100],
    'Avg Tenure' : [df['tenure_months'].mean()],
    'Avg Monthly Charges' : [df['monthly_charges'].mean()]
}

summary_df = pd.DataFrame(summary)

summary_df.to_csv('summary_metrics.csv', index=False)
high_risk.to_csv('high_risk_customers.csv', index=False)

print("Data prepared for Tableau")
print("Files Created:")
print("   - cohort_analysis_data.csv")
print("   - summary_metrics.csv")
print("   - high_risk_customers.csv")
