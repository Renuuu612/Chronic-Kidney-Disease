"""
Clinical Feature Engineering Module for Chronic Kidney Disease Prediction.
Implements the 7 clinically meaningful engineered risk features.
"""

import numpy as np
import pandas as pd


def compute_bp_severity(bp: float) -> int:
    """
    Categorize blood pressure into clinical severity levels (0-4):
    - Level 0 (Normal): bp < 120 mmHg
    - Level 1 (Elevated): 120 <= bp < 130 mmHg
    - Level 2 (Stage 1 Hypertension): 130 <= bp < 140 mmHg
    - Level 3 (Stage 2 Hypertension): 140 <= bp < 180 mmHg
    - Level 4 (Hypertensive Crisis): bp >= 180 mmHg
    Reference: ACC/AHA High Blood Pressure Clinical Practice Guidelines.
    """
    if pd.isna(bp):
        return 0
    bp = float(bp)
    if bp < 120:
        return 0
    elif bp < 130:
        return 1
    elif bp < 140:
        return 2
    elif bp < 180:
        return 3
    else:
        return 4


def compute_hemoglobin_status(hemo: float) -> int:
    """
    Categorize hemoglobin into clinical anemia severity levels (0-4):
    - Level 0 (Normal): hemo >= 13.0 g/dL
    - Level 1 (Mild Anemia): 11.0 <= hemo < 13.0 g/dL
    - Level 2 (Moderate Anemia): 9.0 <= hemo < 11.0 g/dL
    - Level 3 (Severe Anemia): 7.0 <= hemo < 9.0 g/dL
    - Level 4 (Critical / Life-threatening Anemia): hemo < 7.0 g/dL
    Reference: WHO Guidelines on Hemoglobin Concentrations for the Diagnosis of Anemia.
    """
    if pd.isna(hemo):
        return 0
    hemo = float(hemo)
    if hemo >= 13.0:
        return 0
    elif hemo >= 11.0:
        return 1
    elif hemo >= 9.0:
        return 2
    elif hemo >= 7.0:
        return 3
    else:
        return 4


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply 7 clinically meaningful engineered features to the dataset.
    Works consistently on both training DataFrames and single-patient inference.

    Features:
    1. anemia_risk: Hemoglobin below 12.0 g/dL (binary: 0 or 1)
    2. hypertension_risk: Blood pressure above 140 mmHg (binary: 0 or 1)
    3. diabetes_risk: Derived from the diabetes indicator (binary: 0 or 1)
    4. combined_risk_index: Sum of anemia_risk + hypertension_risk + diabetes_risk (0 to 3)
    5. kidney_function_score: Blood urea (bu) / max(serum creatinine (sc), 0.1)
    6. bp_severity: Blood pressure severity tier (0-4)
    7. hemoglobin_status: Hemoglobin status tier (0-4)
    """
    data = df.copy()

    # 1. anemia_risk: Hemoglobin < 12
    if 'hemo' in data.columns:
        data['anemia_risk'] = (pd.to_numeric(data['hemo'], errors='coerce') < 12.0).astype(int)
    else:
        data['anemia_risk'] = 0

    # 2. hypertension_risk: Blood pressure > 140
    if 'bp' in data.columns:
        data['hypertension_risk'] = (pd.to_numeric(data['bp'], errors='coerce') > 140.0).astype(int)
    else:
        data['hypertension_risk'] = 0

    # 3. diabetes_risk: Derived from dm indicator
    if 'dm' in data.columns:
        data['diabetes_risk'] = data['dm'].apply(
            lambda x: 1 if str(x).strip().lower() in ['1', 'yes', 'true'] or (isinstance(x, (int, float)) and x == 1) else 0
        ).astype(int)
    else:
        data['diabetes_risk'] = 0

    # 4. combined_risk_index: Sum of the 3 cardinal comorbidities
    data['combined_risk_index'] = (
        data['anemia_risk'] + data['hypertension_risk'] + data['diabetes_risk']
    ).astype(int)

    # 5. kidney_function_score: Blood urea / max(serum creatinine, 0.1)
    # BUN-to-Creatinine ratio is a standard clinical indicator of renal vs prerenal impairment
    if 'bu' in data.columns and 'sc' in data.columns:
        bu = pd.to_numeric(data['bu'], errors='coerce').fillna(0.0)
        sc = pd.to_numeric(data['sc'], errors='coerce').fillna(0.1)
        safe_sc = np.maximum(sc, 0.1)
        data['kidney_function_score'] = (bu / safe_sc).round(3)
    else:
        data['kidney_function_score'] = 0.0

    # 6. bp_severity: Categorized blood pressure into levels 0-4
    if 'bp' in data.columns:
        data['bp_severity'] = data['bp'].apply(compute_bp_severity).astype(int)
    else:
        data['bp_severity'] = 0

    # 7. hemoglobin_status: Categorized hemoglobin into levels 0-4
    if 'hemo' in data.columns:
        data['hemoglobin_status'] = data['hemo'].apply(compute_hemoglobin_status).astype(int)
    else:
        data['hemoglobin_status'] = 0

    return data
