import pandas as pd
import sqlite3

# Read CSV
df = pd.read_csv('customer_churn_data.csv')

# Connect to SQLite (creates file automatically)
conn = sqlite3.connect('churn_data.db')

# Load data
df.to_sql('customers', conn, if_exists='replace', index=False)

print("Data loaded into SQLite successfully!")
print(f"Total rows: {len(df)}")

conn.close()