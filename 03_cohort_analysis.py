import sqlite3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Load Data
conn = sqlite3.connect('churn_data.db')
df = pd.read_sql_query("SELECT * FROM customers", conn)
conn.close()

print("=" * 50)
print("COHORT ANALYSIS - Customer Retention")
print("=" * 50)

# Create Cohort (group by tenure_months)
print("\n[Phase 1] - Customer Cohort Creation")
print("-" * 50)

df['cohort'] = pd.cut(df['tenure_months'], 
                      bins=[0, 6, 12, 24, 36, 72],
                      labels=['0-6 months', '7-12 months', '13-24 months', '25-36 months', '36+ months'])

print(f"Cohorts created:")
print(df['cohort'].value_counts().sort_index())

# Cohort Churn Rate
print("\n[Phase 2] - Churn Rate by Cohort")
print("=" * 50)

cohort_churn = df.groupby('cohort').agg({
    'customer_id' : 'count',
    'churn' : ['sum', 'mean']
}).round(4)

cohort_churn.columns = ['Total Customers', 'Churned', 'Churn Rate']
cohort_churn['Churn Rate'] = (cohort_churn['Churn Rate'] * 100).round(2).astype(str) + '%'

print(cohort_churn)

# Retention by Contract Type & Cohort
print("\n[Phase 3] - Retention by Contract Type & Cohort")
print("=" * 50)

retention_by_contract = df.groupby(['cohort', 'contract_length'])['churn'].agg(['count', 'sum', 'mean']).round(4)
retention_by_contract.columns = ['Total', 'Churned', 'Churn Rate']
retention_by_contract['Churn Rate'] = (retention_by_contract['Churn Rate'] * 100).round(2)

print(retention_by_contract)

# Retention by Price Tier & Cohort
print("\n[Phase 4] - Retention by Price Tier & Cohort")
print("=" * 50)

df['price_tier'] = pd.cut(df['monthly_charges'],
                          bins=[0, 50, 80, 150],
                          labels = ['Low (<$50)', 'Medium ($50-$80)', 'High (>$80)'])

retention_by_price = df.groupby(['cohort', 'price_tier'])['churn'].agg(['count', 'sum', 'mean']).round(4)
retention_by_price.columns = ['Total', 'Churned', 'Churn Rate']
retention_by_price['Churn Rate'] = (retention_by_price['Churn Rate'] * 100).round(2)

print(retention_by_price)

# Visualization 1 : Churn Rate by Cohort (Bar Chart)
print("\n[PHASE 5] Creating Visualizations")
print("=" * 50)

cohort_summary = df.groupby('cohort').agg({
    'churn': 'mean',
    'customer_id': 'count'    
})

cohort_summary.columns = ['Churn Rate', 'Customer Count']
cohort_summary['Churn Rate'] = cohort_summary['Churn Rate'] * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Churn Rate by Cohort
ax1.bar(cohort_summary.index, cohort_summary['Churn Rate'], color = '#FF6B6B', alpha=0.7, edgecolor = 'black')
ax1.set_ylabel('Churn Rate (%)', fontsize = 12)
ax1.set_xlabel('Customer Cohort', fontsize = 12)
ax1.set_title('Churn Rate by Customer Cohort', fontsize = 12, fontweight='bold')
ax1.grid(alpha = 0.3, axis = 'y')

# Customer count by Cohort
ax2.bar(cohort_summary.index, cohort_summary['Customer Count'], color = '#4ECDC4', alpha=0.7, edgecolor = 'black')
ax2.set_ylabel('Number of Customers', fontsize = 12)
ax2.set_xlabel('Customer Cohort', fontsize = 12)
ax2.set_title('Customer Distribution by Customer Cohort', fontsize = 12, fontweight='bold')
ax2.grid(alpha = 0.3, axis = 'y')

plt.tight_layout()
plt.savefig('cohort_overview.png', dpi = 300)
print("Saved Cohort Overview in (.png) format")

# Visualization 2: Churn Rate by Contract Type & Cohort (Grouped Bar)
print("Creating Grouped Cohort Analysis...")

contract_cohort = df.groupby(['cohort', 'contract_length'])['churn'].mean() * 100
contract_cohort = contract_cohort.unstack()

fig, ax = plt.subplots(figsize = (12, 6))
contract_cohort.plot(kind='bar', ax = ax, width = 0.8, edgecolor = 'black')
ax.set_ylabel('Churn Rate (%)', fontsize = 12)
ax.set_xlabel('Customer Cohort', fontsize = 12)
ax.set_title('Churn Rate by Cohort & Contract Type', fontsize = 14, fontweight = 'bold')
ax.legend(title = 'Contract Type', fontsize = 10)
ax.grid(alpha = 0.3, axis = 'y')
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig('cohort_by_contract.png', dpi = 300)
print('Saved Cohort By Contract in (.png) format')

# Visualization 3: Churn Rate by Price Tier & Cohort
price_cohort = df.groupby(['cohort', 'price_tier'])['churn'].mean() * 100
price_cohort = price_cohort.unstack()

fig, ax = plt.subplots(figsize = (12, 6))
price_cohort.plot(kind='bar', ax = ax, width = 0.8, edgecolor = 'black')
ax.set_ylabel('Churn Rate (%)', fontsize = 12)
ax.set_xlabel('Customer Cohort', fontsize = 12)
ax.set_title('Churn Rate by Cohort & Price Tier', fontsize = 14, fontweight = 'bold')
ax.legend(title = 'Price Tier', fontsize = 10)
ax.grid(alpha = 0.3, axis = 'y')
plt.xticks(rotation = 45)
plt.tight_layout()
plt.savefig('cohort_by_price.png', dpi = 300)
print('Saved Cohort By Price in (.png) format')

# HeatMap: Cohort Retention Matrix
print("Creating Retention Map...")

cohort_matrix = df.groupby(['cohort', 'contract_length']).size().unstack(fill_value=0)

fig, ax = plt.subplots(figsize = (10, 6))
sns.heatmap(cohort_matrix, annot=True, fmt='d', cmap='YlGnBu', cbar_kws={'label': 'Customer Count'}, ax=ax)
ax.set_title('Customer Count: Cohort * Contract Type', fontsize = 14, fontweight = 'bold')
plt.tight_layout()
plt.savefig('cohort_heatmap.png', dpi = 300)
print('Saved Cohort Heatmap in (.png) format')

# Key Insights
print("\n[PHASE 6] Key Insights")
print("=" * 50)

newest = df[df['cohort'] == '0-6 months']['churn'].mean() * 100
oldest = df[df['cohort'] == '36+ months']['churn'].mean() * 100

print(f"Newest customers (0-6) Months: {newest: .1f}% churn")
print(f"Oldest customers (36+) Months: {oldest: .1f}% churn")
print(f"Difference: {newest - oldest: .1f} percentage points")
print(f"Insight: Customer who survive first 12 month are {(oldest/newest) * 100: .1f}% less likely to churn")

cohort_data = df.groupby(['cohort', 'contract_length', 'price_tier']).agg({
    'customer_id': 'count',
    'churn': ['sum', 'mean']
}).reset_index()

cohort_data.columns = ['Cohort', 'Contract_type', 'Price_Tier', 'Total_Customers', 'Churned', 'Churn Rate']
cohort_data['Churn Rate'] = (cohort_data['Churn Rate'] * 100).round(2)
cohort_data.to_csv('cohort_analysis_data.csv', index=False)

print("Saved Cohort Analysis in (.csv) format for TABLEAU")

print("\n" + "=" * 50)
print("Cohort Analysis Complete")
print("=" * 50)
