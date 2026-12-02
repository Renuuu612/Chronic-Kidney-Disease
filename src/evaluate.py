"""
Evaluation and Metrics Analysis Module for Chronic Kidney Disease Prediction.
Provides utilities for loading saved models, running predictions, calculating metrics,
and generating clinical summary tables.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from src.preprocessing import (
    CKDDataProcessor, ALL_FEATURE_COLS, NUMERICAL_COLS, CATEGORICAL_COLS,
    CATEGORICAL_MAPPINGS, sanitize_categorical_value
)

# Clinical validation bounds for the 24 input parameters
NUMERICAL_BOUNDS = {
    'age': (1.0, 120.0),
    'bp': (40.0, 250.0),
    'sg': (1.000, 1.040),
    'al': (0.0, 5.0),
    'su': (0.0, 5.0),
    'bgr': (20.0, 600.0),
    'bu': (1.0, 400.0),
    'sc': (0.1, 50.0),
    'sod': (50.0, 200.0),
    'pot': (1.0, 15.0),
    'hemo': (1.0, 25.0),
    'pcv': (10.0, 65.0),
    'wbcc': (1000.0, 40000.0),
    'rbcc': (1.0, 10.0),
}


def load_deployment_bundle(model_path: str = 'models/best_ckd_pipeline.pkl') -> Optional[Dict[str, Any]]:
    """Load the joblib serialized deployment bundle safely."""
    if not os.path.exists(model_path):
        print(f"[WARNING] Model bundle not found at {model_path}")
        return None
    try:
        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or 'processor' not in bundle or 'pipeline' not in bundle:
            print(f"[WARNING] Incompatible model bundle format at {model_path}")
            return None
        return bundle
    except Exception as e:
        print(f"[ERROR] Failed to load model bundle from {model_path}: {e}")
        return None


def load_model_metrics(metrics_path: str = 'models/all_models_metrics.json') -> Dict[str, Any]:
    """Load pre-computed cross-validation and test metrics safely."""
    if not os.path.exists(metrics_path):
        print(f"[WARNING] Metrics file not found at {metrics_path}")
        return {}
    try:
        with open(metrics_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load metrics from {metrics_path}: {e}")
        return {}


def validate_single_patient_input(raw_input: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """
    Strictly validate all 24 clinical parameters for single-patient prediction.
    Does not silently convert invalid values into valid clinical values.
    """
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    for col in NUMERICAL_COLS:
        raw_val = raw_input.get(col)
        if raw_val is None or str(raw_val).strip() == '':
            errors.append(f"Missing required numerical parameter: {col.upper()}")
            continue
        try:
            val = float(str(raw_val).strip())
        except ValueError:
            errors.append(f"Invalid numerical value for {col.upper()}: '{raw_val}'")
            continue
        if np.isnan(val) or np.isinf(val):
            errors.append(f"Invalid numerical value for {col.upper()}: '{raw_val}'")
            continue
        low, high = NUMERICAL_BOUNDS[col]
        if val < low or val > high:
            errors.append(f"{col.upper()} value ({val}) is outside valid clinical range [{low}, {high}].")
            continue
        cleaned[col] = val

    for col in CATEGORICAL_COLS:
        raw_val = raw_input.get(col)
        if raw_val is None or str(raw_val).strip() == '':
            errors.append(f"Missing required categorical parameter: {col.upper()}")
            continue
        s = str(raw_val).strip().lower()
        allowed = set(CATEGORICAL_MAPPINGS[col].keys())
        if s not in allowed:
            errors.append(f"Invalid category '{raw_val}' for {col.upper()}. Expected one of: {', '.join(sorted(allowed))}.")
            continue
        cleaned[col] = s

    if errors:
        return None, errors
    return cleaned, []


def validate_batch_dataframe(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate an uploaded batch CSV DataFrame:
    - Non-empty
    - All 24 required clinical columns present
    - Numerical columns have valid numeric types (excluding legitimate missing markers)
    - Categorical columns have valid categories (excluding legitimate missing markers)
    """
    if df_raw is None or df_raw.empty:
        raise ValueError("The uploaded CSV file is empty.")

    df = df_raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required_cols = NUMERICAL_COLS + CATEGORICAL_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required clinical column(s): {', '.join(missing_cols)}. "
            f"Expected all 24 UCI clinical parameters."
        )

    missing_markers = {'', '?', 'none', 'nan', 'null'}
    total_missing_cells = 0

    for col in NUMERICAL_COLS:
        series = df[col]
        for idx, val in series.items():
            if pd.isna(val) or str(val).strip().lower() in missing_markers:
                total_missing_cells += 1
                continue
            try:
                num = float(str(val).strip())
                if np.isnan(num) or np.isinf(num):
                    raise ValueError
            except ValueError:
                raise ValueError(
                    f"Invalid numerical data type in column '{col}' at row {idx + 1}: '{val}'."
                )

    for col in CATEGORICAL_COLS:
        allowed = set(CATEGORICAL_MAPPINGS[col].keys())
        for idx, val in df[col].items():
            cleaned = sanitize_categorical_value(val)
            if cleaned is None:
                total_missing_cells += 1
                continue
            if cleaned not in allowed:
                raise ValueError(
                    f"Invalid category in column '{col}' at row {idx + 1}: '{val}'. "
                    f"Expected one of: {', '.join(sorted(allowed))}."
                )

    return df, {'total_rows': len(df), 'imputed_missing_cells': total_missing_cells}


def predict_patient_record(patient_dict: Dict[str, Any], bundle: Optional[Dict[str, Any]] = None, model_name_override: Optional[str] = None) -> Dict[str, Any]:
    """
    Run prediction on a single patient record.
    Uses the exact fitted processor and ML pipeline.
    Optionally allows selecting between Random Forest, XGBoost, and Logistic Regression,
    defaulting to the best validated model.
    """
    if bundle is None:
        bundle = load_deployment_bundle()
    if bundle is None:
        raise RuntimeError("Saved ML model bundle could not be loaded. Please run training first.")

    processor: CKDDataProcessor = bundle['processor']
    
    # Model selection (default to best pipeline)
    if model_name_override and 'all_pipelines' in bundle and model_name_override in bundle['all_pipelines']:
        pipeline = bundle['all_pipelines'][model_name_override]
        model_name = model_name_override
    else:
        pipeline = bundle['pipeline']
        model_name = bundle.get('model_name', 'XGBoost')

    # Convert to DataFrame
    raw_df = pd.DataFrame([patient_dict])

    # Transform using fitted training processor
    X_proc = processor.transform(raw_df)

    # Predict class and probabilities using verified class index mapping
    pred = pipeline.predict(X_proc)[0]
    prob = pipeline.predict_proba(X_proc)[0]
    classes = list(getattr(pipeline, 'classes_', [0, 1]))
    idx_ckd = classes.index(1) if 1 in classes else 1
    idx_not_ckd = classes.index(0) if 0 in classes else 0

    ckd_risk_prob = float(prob[idx_ckd])
    not_ckd_prob = float(prob[idx_not_ckd])
    is_ckd = bool(pred == 1)

    # Clinical risk classification
    if ckd_risk_prob >= 0.75:
        risk_category = "High Risk"
        badge_class = "danger"
    elif ckd_risk_prob >= 0.40:
        risk_category = "Moderate Risk"
        badge_class = "warning"
    else:
        risk_category = "Low Risk"
        badge_class = "success"

    return {
        'prediction': 'CKD' if is_ckd else 'Not CKD',
        'prediction_display': 'CKD Risk Detected' if is_ckd else 'CKD Risk Not Detected',
        'is_ckd': is_ckd,
        'probability_ckd': ckd_risk_prob,
        'probability_not_ckd': not_ckd_prob,
        'risk_category': risk_category,
        'badge_class': badge_class,
        'model_used': model_name,
        'features_engineered': {
            'anemia_risk': int(X_proc['anemia_risk'].iloc[0]),
            'hypertension_risk': int(X_proc['hypertension_risk'].iloc[0]),
            'diabetes_risk': int(X_proc['diabetes_risk'].iloc[0]),
            'combined_risk_index': int(X_proc['combined_risk_index'].iloc[0]),
            'kidney_function_score': float(X_proc['kidney_function_score'].iloc[0]),
            'bp_severity': int(X_proc['bp_severity'].iloc[0]),
            'hemoglobin_status': int(X_proc['hemoglobin_status'].iloc[0])
        }
    }


def predict_batch_csv(df_raw: pd.DataFrame, bundle: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """
    Run batch prediction on uploaded patient DataFrame.
    Returns DataFrame with predictions, probabilities, and clinical risk tiers.
    """
    if bundle is None:
        bundle = load_deployment_bundle()
    if bundle is None:
        raise RuntimeError("Saved ML model bundle could not be loaded. Please run training first.")

    processor: CKDDataProcessor = bundle['processor']
    pipeline = bundle['pipeline']

    # Keep a copy of original for reference
    result_df = df_raw.copy()

    # Preprocess
    X_proc = processor.transform(df_raw)

    preds = pipeline.predict(X_proc)
    classes = list(getattr(pipeline, 'classes_', [0, 1]))
    idx_ckd = classes.index(1) if 1 in classes else 1
    probs = pipeline.predict_proba(X_proc)[:, idx_ckd]

    result_df['CKD_Prediction'] = ['CKD' if p == 1 else 'Not CKD' for p in preds]
    result_df['CKD_Probability'] = (probs * 100).round(2)
    result_df['Risk_Level'] = [
        'High Risk' if p >= 0.75 else ('Moderate Risk' if p >= 0.40 else 'Low Risk')
        for p in probs
    ]
    result_df['Combined_Risk_Index'] = X_proc['combined_risk_index'].values
    result_df['Kidney_Function_Score'] = X_proc['kidney_function_score'].values

    return result_df
