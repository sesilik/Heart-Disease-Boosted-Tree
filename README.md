Heart Disease Prediction Using Boosted Trees

This project develops a boosted tree classification model (XGBoost) to predict heart disease based on clinical patient attributes. It includes data ingestion, SQL-based ETL, machine learning modeling, and visualization of results.

Project Structure
Heart-Disease-Boosted-Tree/
│
├── analysis/
│   ├── etl_sql.py
│   ├── ml_model.py
│   ├── visualization.py
│   ├── sql_queries.sql
│   └── README.md
│
├── data/
│   ├── raw/
│   │   └── heart_cleveland_upload.csv
│   └── processed/
│       └── heart.db
│
├── models/
│   └── xgb_heart_model.pkl
│
├── outputs/
│   ├── confusion_matrix.png
│   └── roc_curve.png

Data Source

Dataset: Heart Disease UCI Cleveland
Modified version provided as:
data/raw/heart_cleveland_upload.csv

The target variable is:

condition = 1  (heart disease present)
condition = 0  (no disease)

1. ETL Pipeline (SQLite)

Script: analysis/etl_sql.py

Performs:

Load raw CSV

Clean column names

Store raw + cleaned tables inside SQLite (heart.db)

Run:

python3 analysis/etl_sql.py

2. Machine Learning Model (XGBoost)

Script: analysis/ml_model.py

Steps:

Load cleaned table from SQLite

Train/test split

Train XGBoost classifier

Evaluate accuracy, precision, recall

Save trained model to models/xgb_heart_model.pkl

Run:

python3 analysis/ml_model.py

3. Visualizations

Script: analysis/visualization.py

Produces:

Confusion matrix

ROC curve

Saved under outputs/.

Run:

python3 analysis/visualization.py

Model Performance (Example)

Accuracy: ~0.72

Balanced precision & recall

Confusion matrix and ROC saved in outputs

Technologies Used

Python 3

Pandas

SQLite

XGBoost

scikit-learn

Matplotlib

Seaborn
