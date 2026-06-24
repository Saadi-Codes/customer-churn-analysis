import sqlite3
import pandas as pd

conn = sqlite3.connect('churn_data.db')

#Churn Rate query
print("Churn Rate:")
q1 = pd.read_sql_query("""
SELECT
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage
FROM customers;
""", conn)
print(q1)
print()

# Churn by Contract Type
print("Churn by Contract Type:")
q2 = pd.read_sql_query("""
SELECT
    contract_length,
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage
FROM customers
GROUP BY contract_length
ORDER BY churn_rate_percentage DESC;
""", conn)
print(q2)
print()

# Churn by Tenure
print("Churn by Tenure:")
q3 = pd.read_sql_query("""
SELECT
    CASE
        WHEN tenure_months < 12 THEN '0-11 months'
        WHEN tenure_months BETWEEN 12 AND 24 THEN '12-24 months'
        WHEN tenure_months BETWEEN 25 AND 36 THEN '25-36 months'
        ELSE '36+ months'
    END as tenure_group,
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage
FROM customers
GROUP BY tenure_group
ORDER BY churn_rate_percentage DESC;
""", conn)
print(q3)
print()

# Churn by Monthly Charges
print("Churn by Monthly Charges:")
q4 = pd.read_sql_query("""
SELECT
    CASE
        WHEN monthly_charges < 50 THEN 'LOW (<$50)'
        WHEN monthly_charges < 80 THEN 'Medium ($50-80)'
        ELSE 'High (>$80)'
    END as price_tier,
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage
FROM customers
GROUP BY price_tier
ORDER BY churn_rate_percentage DESC;
""", conn)
print(q4)
print()

#Churn by Support Tickets
print("Churn by Support Tickets:")
q5 = pd.read_sql_query("""
SELECT
    support_tickets,
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage
FROM customers
GROUP BY support_tickets
ORDER BY churn_rate_percentage DESC;
""", conn)
print(q5)
print()

#High risk segments
print("High Risk Segments (Month-to-Month and High Monthly Charges (>$70):")
q6 = pd.read_sql_query("""
SELECT
    contract_length,
    CASE WHEN monthly_charges > 70 THEN 'High Charges (>$70)' ELSE 'Low Charges (<= $70)' END as price_tier,
    COUNT(*) as Total_Customers,
    SUM(churn) as Churned_Customers,
    ROUND(CAST(SUM(churn) AS FLOAT) / COUNT(*) * 100, 2) as churn_rate_percentage,
    ROUND(AVG(tenure_months), 1) as avg_tenure_months
FROM customers
WHERE contract_length = 'month-to-month'
GROUP BY contract_length, price_tier
ORDER BY churn_rate_percentage DESC;
""", conn)
print(q6)
print()

conn.close()