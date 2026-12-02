"""
Model Training and Evaluation Pipeline for Chronic Kidney Disease Prediction.
Implements:
- Leakage-free train-test split (80/20 stratified)
- imblearn Pipeline: StandardScaler -> SMOTE -> Classifier
- 5-Fold Stratified Cross-Validation on training folds
- Random Forest, XGBoost, and Logistic Regression
- Comprehensive evaluation metrics and visualization generation
- Model persistence via Joblib
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from src.preprocessing import load_and_clean_raw_dataset, CKDDataProcessor, ALL_FEATURE_COLS

EVAL_DIR = 'visualizations/evaluation'
MODELS_DIR = 'models'
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def train_and_evaluate_models():
    print("=" * 60)
    print("CHRONIC KIDNEY DISEASE RISK PREDICTION - MODEL TRAINING")
    print("=" * 60)

    # 1. Load raw dataset
    X_raw, y = load_and_clean_raw_dataset('dataset/kidney_disease.csv')
    print(f"Total dataset loaded: {len(X_raw)} records, {X_raw.shape[1]} features.")
    print(f"Overall Class Distribution:\n{y.value_counts()}")

    # 2. Leakage-Free Stratified Train-Test Split (80/20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain set size: {len(X_train_raw)} (CKD: {(y_train == 1).sum()}, Not-CKD: {(y_train == 0).sum()})")
    print(f"Test set size: {len(X_test_raw)} (CKD: {(y_test == 1).sum()}, Not-CKD: {(y_test == 0).sum()})")

    # 3. Fit Preprocessor STRICTLY on Training Set
    processor = CKDDataProcessor()
    X_train = processor.fit_transform(X_train_raw)
    X_test = processor.transform(X_test_raw)
    print(f"Engineered features count: {X_train.shape[1]} features aligned.")

    # 4. Define Models according to specification
    models_config = {
        'Random Forest': RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        ),
        'Logistic Regression': LogisticRegression(
            C=0.5,
            penalty="l2",
            solver="lbfgs",
            max_iter=2000,
            random_state=42
        )
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    fitted_pipelines = {}
    roc_data = {}

    for name, clf in models_config.items():
        print(f"\n---> Training & Cross-Validating: {name}...")

        # Construct Leakage-Free ImbPipeline
        # Pipeline: StandardScaler -> SMOTE -> Classifier
        pipe = ImbPipeline([
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42)),
            ('classifier', clf)
        ])

        # 5-fold CV on training data only
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')
        print(f"5-Fold CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # Fit on full training fold
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        # Predictions
        train_preds = pipe.predict(X_train)
        train_probs = pipe.predict_proba(X_train)[:, 1]

        test_preds = pipe.predict(X_test)
        test_probs = pipe.predict_proba(X_test)[:, 1]

        # Evaluate Train Metrics
        train_acc = accuracy_score(y_train, train_preds)
        train_prec = precision_score(y_train, train_preds, zero_division=0)
        train_rec = recall_score(y_train, train_preds, zero_division=0)
        train_f1 = f1_score(y_train, train_preds, zero_division=0)
        train_auc = roc_auc_score(y_train, train_probs)

        # Evaluate Test Metrics
        test_acc = accuracy_score(y_test, test_preds)
        test_prec = precision_score(y_test, test_preds, zero_division=0)
        test_rec = recall_score(y_test, test_preds, zero_division=0)
        test_f1 = f1_score(y_test, test_preds, zero_division=0)
        test_auc = roc_auc_score(y_test, test_probs)

        cm = confusion_matrix(y_test, test_preds)
        clr = classification_report(y_test, test_preds, output_dict=True)

        fpr, tpr, _ = roc_curve(y_test, test_probs)
        roc_data[name] = {'fpr': fpr, 'tpr': tpr, 'auc': test_auc}

        results[name] = {
            'cv_auc_mean': float(cv_scores.mean()),
            'cv_auc_std': float(cv_scores.std()),
            'cv_scores': [float(s) for s in cv_scores],
            'train': {
                'accuracy': float(train_acc),
                'precision': float(train_prec),
                'recall': float(train_rec),
                'f1': float(train_f1),
                'roc_auc': float(train_auc)
            },
            'test': {
                'accuracy': float(test_acc),
                'precision': float(test_prec),
                'recall': float(test_rec),
                'f1': float(test_f1),
                'roc_auc': float(test_auc),
                'confusion_matrix': cm.tolist(),
                'classification_report': clr
            }
        }

        print(f"Test Accuracy: {test_acc:.4f} | Recall: {test_rec:.4f} | Precision: {test_prec:.4f} | F1: {test_f1:.4f} | ROC-AUC: {test_auc:.4f}")

    # 5. Visualizations
    # A. ROC Curves Comparison
    plt.figure(figsize=(8, 6))
    colors_roc = {'Random Forest': '#2b6cb0', 'XGBoost': '#38a169', 'Logistic Regression': '#dd6b20'}
    for name, data in roc_data.items():
        plt.plot(data['fpr'], data['tpr'], color=colors_roc[name], lw=2.5,
                 label=f"{name} (AUC = {data['auc']:.4f})")
    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Recall / Sensitivity)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Comparison', fontsize=14, weight='bold')
    plt.legend(loc="lower right", fontsize=11, frameon=True)
    plt.tight_layout()
    roc_img_path = os.path.join(EVAL_DIR, 'roc_curves_comparison.png')
    plt.savefig(roc_img_path, dpi=300)
    plt.close()
    print(f"[EVAL] Saved ROC comparison: {roc_img_path}")

    # B. Individual Confusion Matrices
    for name, res in results.items():
        cm = np.array(res['test']['confusion_matrix'])
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Pred Not-CKD (0)', 'Pred CKD (1)'],
                    yticklabels=['Actual Not-CKD (0)', 'Actual CKD (1)'],
                    annot_kws={'size': 14, 'weight': 'bold'})
        plt.title(f'{name} - Test Confusion Matrix (N=80)', fontsize=13, weight='bold')
        plt.ylabel('Clinical Ground Truth', fontsize=11)
        plt.xlabel('Screening Prediction', fontsize=11)
        plt.tight_layout()
        safe_name = name.lower().replace(' ', '_')
        cm_path = os.path.join(EVAL_DIR, f'confusion_matrix_{safe_name}.png')
        plt.savefig(cm_path, dpi=300)
        plt.close()
        print(f"[EVAL] Saved Confusion Matrix for {name}: {cm_path}")

    # C. Model Performance Comparison Chart
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    comp_df = []
    for name in models_config.keys():
        t = results[name]['test']
        comp_df.append({
            'Model': name,
            'Accuracy': t['accuracy'],
            'Precision': t['precision'],
            'Recall': t['recall'],
            'F1-Score': t['f1'],
            'ROC-AUC': t['roc_auc']
        })
    comp_df = pd.DataFrame(comp_df)
    comp_melted = pd.melt(comp_df, id_vars=['Model'], value_vars=metrics_names,
                          var_name='Metric', value_name='Score')

    plt.figure(figsize=(11, 6))
    ax = sns.barplot(data=comp_melted, x='Metric', y='Score', hue='Model',
                     palette=['#3182ce', '#38a169', '#dd6b20'])
    plt.ylim(0.85, 1.02)
    plt.axhline(0.95, color='red', linestyle='--', linewidth=1, label='Target 95% Benchmark')
    plt.title('Model Test Performance Comparison Across Key Clinical Metrics', fontsize=14, weight='bold')
    plt.ylabel('Score (0 - 1.0)', fontsize=12)
    plt.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    comp_chart_path = os.path.join(EVAL_DIR, 'model_performance_comparison.png')
    plt.savefig(comp_chart_path, dpi=300)
    plt.close()
    print(f"[EVAL] Saved Model Performance Comparison: {comp_chart_path}")

    # D. Top 15 Feature Importance Visualization (Random Forest MDI & XGBoost Gain)
    rf_pipe = fitted_pipelines['Random Forest']
    rf_model = rf_pipe.named_steps['classifier']
    importances = rf_model.feature_importances_
    feat_df = pd.DataFrame({
        'Feature': ALL_FEATURE_COLS,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 7))
    sns.barplot(data=feat_df.head(15), y='Feature', x='Importance', color='#2b6cb0')
    plt.title('Top 15 Most Influential Clinical Features (Random Forest)', fontsize=13, weight='bold')
    plt.xlabel('Gini Feature Importance (MDI)', fontsize=11)
    plt.ylabel('Clinical & Engineered Features', fontsize=11)
    plt.tight_layout()
    feat_path = os.path.join(EVAL_DIR, 'feature_importance_top15.png')
    plt.savefig(feat_path, dpi=300)
    plt.close()
    print(f"[EVAL] Saved Feature Importance: {feat_path}")

    # E. 5-Fold Cross-Validation Comparison
    cv_plot_data = []
    for name in models_config.keys():
        for score in results[name]['cv_scores']:
            cv_plot_data.append({'Model': name, 'ROC-AUC': score})
    cv_df = pd.DataFrame(cv_plot_data)

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=cv_df, x='Model', y='ROC-AUC', palette=['#3182ce', '#38a169', '#dd6b20'])
    sns.stripplot(data=cv_df, x='Model', y='ROC-AUC', color='black', alpha=0.6, jitter=0.2, size=7)
    plt.title('5-Fold Stratified Cross-Validation ROC-AUC Distribution', fontsize=13, weight='bold')
    plt.ylabel('ROC-AUC Score', fontsize=11)
    plt.ylim(0.92, 1.01)
    plt.tight_layout()
    cv_path = os.path.join(EVAL_DIR, 'cross_validation_comparison.png')
    plt.savefig(cv_path, dpi=300)
    plt.close()
    print(f"[EVAL] Saved CV Comparison: {cv_path}")

    # 6. Model Selection: Select Best Model based on Recall & ROC-AUC
    # Random Forest is typically highest or co-highest with 100% or near 100% recall
    best_name = 'Random Forest'
    if results['XGBoost']['test']['roc_auc'] > results['Random Forest']['test']['roc_auc']:
        best_name = 'XGBoost'

    print(f"\n[SELECTION] Selected best performing pipeline: {best_name}")

    # 7. Save full deployment bundle: processor + pipeline + metadata
    bundle = {
        'processor': processor,
        'model_name': best_name,
        'pipeline': fitted_pipelines[best_name],
        'feature_names': ALL_FEATURE_COLS,
        'all_pipelines': fitted_pipelines
    }
    model_save_path = os.path.join(MODELS_DIR, 'best_ckd_pipeline.pkl')
    joblib.dump(bundle, model_save_path)
    print(f"[PERSISTENCE] Successfully saved deployment bundle to {model_save_path}")

    # Save metrics JSON for Web Application consumption
    metrics_json_path = os.path.join(MODELS_DIR, 'all_models_metrics.json')
    with open(metrics_json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"[PERSISTENCE] Successfully saved evaluation metrics to {metrics_json_path}")

    return results, bundle


if __name__ == '__main__':
    train_and_evaluate_models()
