"""
Clinical Data Preprocessing Module for Chronic Kidney Disease Prediction.
Handles data cleaning, categorical encoding, median/mode imputation, and feature alignment.
Ensures zero data leakage by fitting statistics strictly on training data.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from src.feature_engineering import engineer_clinical_features

# Canonical categorical encoding mappings
CATEGORICAL_MAPPINGS = {
    'rbc': {'normal': 0, 'abnormal': 1},
    'pc': {'normal': 0, 'abnormal': 1},
    'pcc': {'notpresent': 0, 'present': 1},
    'ba': {'notpresent': 0, 'present': 1},
    'htn': {'no': 0, 'yes': 1},
    'dm': {'no': 0, 'yes': 1},
    'cad': {'no': 0, 'yes': 1},
    'appet': {'good': 0, 'poor': 1},
    'pe': {'no': 0, 'yes': 1},
    'ane': {'no': 0, 'yes': 1}
}

CATEGORICAL_COLS = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']

NUMERICAL_COLS = [
    'age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot',
    'hemo', 'pcv', 'wbcc', 'rbcc'
]

ENGINEERED_COLS = [
    'anemia_risk', 'hypertension_risk', 'diabetes_risk',
    'combined_risk_index', 'kidney_function_score',
    'bp_severity', 'hemoglobin_status'
]

ALL_FEATURE_COLS = NUMERICAL_COLS + CATEGORICAL_COLS + ENGINEERED_COLS


def sanitize_categorical_value(val: Any) -> Optional[str]:
    """Clean whitespace, tabs, and common data anomalies in categorical fields."""
    if pd.isna(val) or val is None:
        return None
    val_str = str(val).strip().lower()
    # Handle tabs or malformed values (e.g. '\tno', '\tyes')
    val_str = val_str.replace('\t', '').replace('\n', '').strip()
    if val_str in ['?', '', 'none', 'nan', 'null']:
        return None
    return val_str


def clean_target_value(val: Any) -> Optional[int]:
    """Clean target column: ckd -> 1, notckd -> 0."""
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip().lower().replace('\t', '')
    if 'notckd' in s:
        return 0
    elif 'ckd' in s:
        return 1
    return None


class CKDDataProcessor:
    """
    Fitted Data Preprocessor ensuring zero leakage.
    Learns medians (for numerical columns) and modes (for categorical columns)
    strictly from the training fold, and applies identical transformations during inference.
    """

    def __init__(self):
        self.numerical_medians: Dict[str, float] = {}
        self.categorical_modes: Dict[str, int] = {}
        self.feature_columns = ALL_FEATURE_COLS
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """Fit imputation statistics on training data."""
        df = X.copy()
        # Clean column names
        df.columns = [c.strip().lower() for c in df.columns]

        # 1. Compute numerical medians
        for col in NUMERICAL_COLS:
            if col in df.columns:
                num_series = pd.to_numeric(df[col], errors='coerce')
                med = num_series.median()
                self.numerical_medians[col] = float(med if not pd.isna(med) else 0.0)
            else:
                self.numerical_medians[col] = 0.0

        # 2. Compute categorical modes (after mapping to binary)
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                cleaned = df[col].apply(sanitize_categorical_value)
                mapped = cleaned.map(CATEGORICAL_MAPPINGS[col])
                mode_val = mapped.mode()
                self.categorical_modes[col] = int(mode_val[0]) if len(mode_val) > 0 else 0
            else:
                self.categorical_modes[col] = 0

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform input data using fitted statistics and clinical feature engineering."""
        if not self.is_fitted:
            raise ValueError("Processor must be fitted before transforming data.")

        df = X.copy()
        df.columns = [c.strip().lower() for c in df.columns]

        # Remove id column if present
        if 'id' in df.columns:
            df = df.drop(columns=['id'])

        # 1. Impute and convert numerical columns
        for col in NUMERICAL_COLS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(self.numerical_medians[col])
            else:
                df[col] = self.numerical_medians[col]

        # 2. Clean, map, and impute categorical columns
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                cleaned = df[col].apply(sanitize_categorical_value)
                mapped = cleaned.map(CATEGORICAL_MAPPINGS[col])
                df[col] = mapped.fillna(self.categorical_modes[col]).astype(int)
            else:
                df[col] = self.categorical_modes[col]

        # 3. Apply the 7 clinically engineered features
        df = engineer_clinical_features(df)

        # Ensure correct column ordering
        return df[self.feature_columns]

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)


def load_and_clean_raw_dataset(csv_path: str = 'dataset/kidney_disease.csv') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load raw CSV, sanitize column names, remove ID, clean target,
    and return raw X and y prior to any split.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if 'id' in df.columns:
        df = df.drop(columns=['id'])

    target_col = 'class' if 'class' in df.columns else 'classification'
    if target_col not in df.columns:
        raise KeyError(f"Target column not found in dataset. Columns: {df.columns.tolist()}")

    # Clean target
    y = df[target_col].apply(clean_target_value)
    # Drop rows where target is missing if any
    valid_idx = ~y.isna()
    y = y[valid_idx].astype(int)
    X = df.loc[valid_idx].drop(columns=[target_col])

    return X, y
