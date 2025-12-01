Heart Disease Prediction Using Boosted Trees

This project builds an end-to-end machine learning pipeline for predicting heart disease using the Cleveland Heart Disease dataset. It includes SQL-based ETL, exploratory analysis, a boosted tree model (XGBoost), and evaluation visualizations such as ROC curve, confusion matrix, and feature importance.

Project Overview

This project demonstrates:

Loading and cleaning structured healthcare data

Writing SQL-based ETL pipelines

Training a boosted-tree classifier (XGBoost)

Evaluating performance using classification metrics

Visualizing model behavior and diagnostic charts

Saving trained models for later use

The goal is to assess how well a model can predict heart disease presence from common clinical variables.

Dataset

The dataset contains 297 rows and 14 clinical features, including:

Age

Sex

Chest pain type (cp)

Resting blood pressure (trestbps)

Cholesterol (chol)

Fasting blood sugar (fbs)

Resting ECG (restecg)

Max heart rate (thalach)

Exercise-induced angina (exang)

ST depression (oldpeak)

Slope of ST segment (slope)

Number of major vessels (ca)

Thalassemia (thal)

condition — target variable (1 = heart disease, 0 = healthy)
Heart-Disease-Boosted-Tree/
│
├── analysis/
│   ├── etl_sql.py            # Loads raw CSV, cleans data, stores SQLite DB
│   ├── ml_model.py           # Boosted tree classifier + evaluation
│   └── visualization.py      # ROC curve, confusion matrix, feature importance
│
├── data/
│   ├── raw/
│   │   └── heart_cleveland_upload.csv
│   └── processed/
│       └── heart.db
│
├── models/
│   └── xgb_heart_model.pkl   # Saved trained XGBoost model
│
├── outputs/
│   ├── feature_importance.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── requirements.txt
└── README.md
Model Performance

After training the XGBoost classifier:

Accuracy: ~0.72

Good balance between precision and recall

Confusion matrix shows reasonable performance across both classes

Feature importance highlights variables most predictive of heart diseaseVisualizations
Feature Importance

Shows which clinical variables contributed most to the model’s decisions.

outputs/feature_importance.png

Confusion Matrix

Displays prediction accuracy across true and false classifications.

outputs/confusion_matrix.png

ROC Curve

Evaluates performance across thresholds using AUC score.

outputs/roc_curve.png

How to Run This Project

Install dependencies:

pip3 install -r requirements.txt


Perform ETL:

python3 analysis/etl_sql.py


Train the model:

python3 analysis/ml_model.py


Generate visualizations:

python3 analysis/visualization.py

Technologies Used

Python

Pandas

SQLite

XGBoost

Scikit-Learn

Matplotlib & Seaborn

Purpose

This project demonstrates:

Data engineering skills

Applied machine learning

SQL workflow integration

Healthcare analytics experience

End-to-end modeling pipeline competency
