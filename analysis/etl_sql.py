import pandas as pd
import sqlite3
import os

# Paths
raw_path = os.path.join("..", "data", "raw", "heart_cleveland_upload.csv")
db_path = os.path.join("..", "data", "processed", "heart.db")

# Load CSV
print("Loading data from:", raw_path)
df = pd.read_csv(raw_path)

# Connect to SQLite database
conn = sqlite3.connect(db_path)

# Save raw table
df.to_sql("heart_raw", conn, if_exists="replace", index=False)

# Clean column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Save cleaned version
df.to_sql("heart_clean", conn, if_exists="replace", index=False)

conn.close()

print("✔ ETL complete. Database created at:", db_path)

