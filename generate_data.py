import pandas as pd
import numpy as np
from datetime import datetime, timedelta

#random seed for reproducability
np.random.seed(42)

#no. of customers
num_customers = 10000

#Generate Data
data = {
    'customer_id': range(1000, 1000 + num_customers),
    
    #Tenure in months
    'tenure_months': np.random.randint(1,73, num_customers),
    
    #Monthly charges between $20 and $120
    'monthly_charges': np.random.choice(
        [19.99, 29.99, 49.99, 69.99, 99.99, 119.99], num_customers
    ),
    
    #Contract length
    'contract_length': np.random.choice(
        ['month-to-month', '1-year', '2-year'],
        num_customers,
        p=[0.5, 0.3, 0.2]
    ),
    
    #Internet service type
    'internet_service': np.random.choice(
        ['DSL', 'Fiber optic', 'No'],
        num_customers
    ),
    
    #support tickets
    'support_tickets': np.random.poisson(0.5, num_customers),
    
    #paperless_billing
    'paperless_billing': np.random.choice([0,1], num_customers),
    
    #payment method
    'payment_method': np.random.choice(
        ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'],
        num_customers
    )
}

#Calculate total charges
data['total_charges']= data['tenure_months'] * data['monthly_charges']

#Generate last payment date
today = datetime.now()
data['last_payment_date']= [
    (today - timedelta(days=np.random.randint(0, 30))).strftime('%Y-%m-%d') for _ in range(num_customers)
]

#Churn Target
# Churn more likely to churn if:
# - Tenure is short
# - Monthly charges are high
# - Contract is month-to-month
# - High number of support tickets (frustrated)
# - fiber optic internet (more expensive) or (bad service)

churn_prob = []
for i in range(num_customers):
    prob = 0.1  # base probability
    
    #short tenure, most likely to churn
    if data['tenure_months'][i] < 12:
        prob += 0.15
        
    #high monthly charges, more likely to churn
    if data['monthly_charges'][i] > 70:
        prob += 0.20
    
    #month-to-month contract, more likely to churn
    if data['contract_length'][i] == 'month-to-month':
        prob += 0.20
        
    #more support tickets, more likely to churn
    if data['support_tickets'][i] > 2:
        prob += 0.25
        
    #fiber optic internet, more likely to churn
    if data['internet_service'][i] == 'Fiber optic':
        prob += 0.05
        
    #electronic check payment method, more likely to churn
    if data['payment_method'][i] == 'Electronic check':
        prob += 0.05
    
    churn_prob.append(min(prob, 0.95)) #Cap at 95% probability
    
data['churn'] = [1 if np.random.random() < prob else 0
                   for prob in churn_prob]

df = pd.DataFrame(data)

df.to_csv('customer_churn_data.csv', index=False)

print("Data generation complete. Dataset saved as 'customer_churn_data.csv'.")
print(f"total records: {len(df)}")
print(f"Churn rate: {df['churn'].mean():.1%}")
print("Sample data:")
print(df.head())

