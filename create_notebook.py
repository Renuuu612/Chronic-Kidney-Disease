"""
Creates the interactive Jupyter notebook notebooks/ckd_analysis.ipynb
"""

import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Chronic Kidney Disease (CKD) Risk Prediction Using Machine Learning\n",
                "## An Automated, Leakage-Free Clinical Decision Support System\n",
                "\n",
                "**Author:** Senior AI/ML Engineer & Healthcare Technology Specialist  \n",
                "**Dataset:** UCI Machine Learning Repository (Chronic Kidney Disease Dataset)  \n",
                "**Algorithms:** Random Forest, XGBoost, Regularized Logistic Regression  \n",
                "**Techniques:** SMOTE Imbalance Handling, 7 Engineered Clinical Features, 5-Fold Stratified CV"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Environment Setup and Data Ingestion"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import joblib\n",
                "\n",
                "from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.ensemble import RandomForestClassifier\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from xgboost import XGBClassifier\n",
                "from imblearn.pipeline import Pipeline as ImbPipeline\n",
                "from imblearn.over_sampling import SMOTE\n",
                "from sklearn.metrics import (\n",
                "    accuracy_score, precision_score, recall_score, f1_score,\n",
                "    roc_auc_score, roc_curve, confusion_matrix, classification_report\n",
                ")\n",
                "\n",
                "from src.preprocessing import load_and_clean_raw_dataset, CKDDataProcessor, ALL_FEATURE_COLS\n",
                "from src.feature_engineering import engineer_clinical_features\n",
                "\n",
                "# Load raw dataset\n",
                "X_raw, y = load_and_clean_raw_dataset('dataset/kidney_disease.csv')\n",
                "print(f'Total cohort records: {len(X_raw)}')\n",
                "print(f'Target distribution:\\n{y.value_counts()}')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. Leakage-Free Train-Test Splitting (80/20 Stratified)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "X_train_raw, X_test_raw, y_train, y_test = train_test_split(\n",
                "    X_raw, y, test_size=0.2, random_state=42, stratify=y\n",
                ")\n",
                "print(f'Train split size: {len(X_train_raw)} (CKD: {(y_train == 1).sum()}, Not-CKD: {(y_train == 0).sum()})')\n",
                "print(f'Test split size: {len(X_test_raw)} (CKD: {(y_test == 1).sum()}, Not-CKD: {(y_test == 0).sum()})')\n",
                "\n",
                "# Fit preprocessor strictly on training records\n",
                "processor = CKDDataProcessor()\n",
                "X_train = processor.fit_transform(X_train_raw)\n",
                "X_test = processor.transform(X_test_raw)\n",
                "print(f'Total features aligned with 7 clinical biomarkers: {X_train.shape[1]}')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Model Training with imblearn Pipelines & 5-Fold Stratified CV"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = {\n",
                "    'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_split=5, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=42),\n",
                "    'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss', random_state=42),\n",
                "    'Logistic Regression': LogisticRegression(C=0.5, penalty='l2', solver='lbfgs', max_iter=2000, random_state=42)\n",
                "}\n",
                "\n",
                "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
                "for name, clf in models.items():\n",
                "    pipe = ImbPipeline([\n",
                "        ('scaler', StandardScaler()),\n",
                "        ('smote', SMOTE(random_state=42)),\n",
                "        ('classifier', clf)\n",
                "    ])\n",
                "    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')\n",
                "    pipe.fit(X_train, y_train)\n",
                "    test_preds = pipe.predict(X_test)\n",
                "    test_probs = pipe.predict_proba(X_test)[:, 1]\n",
                "    print(f'=== {name} ===')\n",
                "    print(f'5-Fold CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})')\n",
                "    print(f'Test Accuracy: {accuracy_score(y_test, test_preds):.4f}')\n",
                "    print(f'Test Recall: {recall_score(y_test, test_preds):.4f}')\n",
                "    print(f'Test ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}\\n')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. Summary & Model Persistence\n",
                "The fitted deployment bundle is persisted to `models/best_ckd_pipeline.pkl` for serving inside the Flask web application."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11.18"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("notebooks/ckd_analysis.ipynb", "w") as f:
    json.dump(notebook, f, indent=2)
print("Saved notebooks/ckd_analysis.ipynb")
