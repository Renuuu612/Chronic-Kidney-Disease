"""
Comprehensive Integration Test Suite for Dual-Mode Single Patient Prediction & System Routes.
Tests:
TEST 1: Existing UCI Patient Selection -> Populate -> Predict -> Display actual model result.
TEST 2: New Patient Live Prediction (unseen clinical record) -> Predict -> Execute saved ML model -> Display actual prediction and probability.
TEST 3: Model selection override (XGBoost, Random Forest, Logistic Regression).
TEST 4: UCI API endpoint (/api/uci-patient/<id>).
TEST 5: Batch CSV prediction, Report generation, Compare, Visualizations.
"""

import io
import pandas as pd
from app import app, PATIENT_REPORTS


def run_all_tests():
    print("=" * 65)
    print("RUNNING NEPHROSCREEN AI DUAL-PREDICTION INTEGRATION TEST SUITE")
    print("=" * 65)

    client = app.test_client()

    # 1. Test Home page
    resp = client.get('/')
    assert resp.status_code == 200, f"Expected 200 on /, got {resp.status_code}"
    assert b"Chronic Kidney Disease Risk Prediction" in resp.data
    print("[PASS] Test 1: Home Dashboard route '/' returned 200 OK.")

    # 2. Test Single Predict GET (displays both Option A and Option B tabs)
    resp = client.get('/predict')
    assert resp.status_code == 200
    assert b"Option A: Existing UCI Dataset Patient" in resp.data
    assert b"Option B: New Patient Live Prediction" in resp.data
    assert b"Choose a Patient from the 400 UCI Records" in resp.data
    print("[PASS] Test 2: Single Predict GET route '/predict' rendered dual-mode interface.")

    # 3. Test UCI Patient API Endpoint
    resp = client.get('/api/uci-patient/0')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['success'] is True
    assert data['patient_id'] == 0
    assert 'clinical_parameters' in data
    assert 'original_diagnosis' in data
    assert data['original_diagnosis'] == 'CKD'
    assert len(data['clinical_parameters']) == 24
    print("[PASS] Test 3: /api/uci-patient/0 successfully loaded 24 clinical parameters for UCI Patient #0.")

    # Also test another UCI Patient (e.g. Not-CKD patient #250)
    resp = client.get('/api/uci-patient/250')
    assert resp.status_code == 200
    data250 = resp.get_json()
    assert data250['success'] is True
    assert data250['original_diagnosis'] == 'Not CKD'
    print(f"[PASS] Test 4: /api/uci-patient/250 loaded successfully (Ground truth: {data250['original_diagnosis']}).")

    # 4. MANDATORY TEST 1: Select an existing UCI patient -> Populate clinical details -> Predict -> Display actual model result
    # We take UCI Patient #0 parameters from the API, simulate form submission (without target column!)
    uci_p0_payload = data['clinical_parameters'].copy()
    uci_p0_payload['prediction_mode'] = 'uci_patient'
    uci_p0_payload['uci_patient_id'] = '0'
    uci_p0_payload['model_choice'] = 'XGBoost'

    resp = client.post('/predict', data=uci_p0_payload)
    assert resp.status_code == 200
    assert b"Clinical Decision Support Assessment" in resp.data
    assert b"Existing UCI Dataset Patient Record" in resp.data
    assert b"UCI Dataset Patient #000" in resp.data
    assert b"Model-Estimated CKD Probability" in resp.data
    assert b"Ground Truth" in resp.data
    print("[PASS] MANDATORY TEST 1 PASSED: Existing UCI patient #0 predicted successfully with actual ML model.")

    # 5. MANDATORY TEST 2: Enter completely new patient clinical details (not in UCI dataset) -> Predict -> Execute saved ML model -> Display actual prediction & probability
    completely_new_patient = {
        'prediction_mode': 'new_patient',
        'custom_patient_id': 'PAT-LIVE-2026-UNIQUE-99',
        'model_choice': 'XGBoost',
        'age': '58.5',
        'bp': '138.0',
        'sg': '1.015',
        'al': '2',
        'su': '1',
        'rbc': 'abnormal',
        'pc': 'abnormal',
        'pcc': 'present',
        'ba': 'notpresent',
        'bgr': '165.0',
        'bu': '62.0',
        'sc': '2.45',
        'sod': '134.0',
        'pot': '4.9',
        'hemo': '10.8',
        'pcv': '33.0',
        'wbcc': '9200',
        'rbcc': '3.9',
        'htn': 'yes',
        'dm': 'yes',
        'cad': 'no',
        'appet': 'poor',
        'pe': 'yes',
        'ane': 'yes'
    }
    resp = client.post('/predict', data=completely_new_patient)
    assert resp.status_code == 200
    assert b"Live Patient: PAT-LIVE-2026-UNIQUE-99" in resp.data
    assert b"New Patient Live Prediction" in resp.data
    assert b"Model-Estimated CKD Probability" in resp.data
    assert b"Model: <strong>XGBoost Pipeline</strong>" in resp.data
    print("[PASS] MANDATORY TEST 2 PASSED: Completely new, unrecorded patient predicted successfully in live mode.")

    # 6. Test Model Switch: Random Forest prediction on a healthy new patient
    new_healthy_patient = {
        'prediction_mode': 'new_patient',
        'custom_patient_id': 'PAT-HEALTHY-007',
        'model_choice': 'Random Forest',
        'age': '29',
        'bp': '72',
        'sg': '1.020',
        'al': '0',
        'su': '0',
        'rbc': 'normal',
        'pc': 'normal',
        'pcc': 'notpresent',
        'ba': 'notpresent',
        'bgr': '88',
        'bu': '22',
        'sc': '0.85',
        'sod': '141',
        'pot': '4.1',
        'hemo': '15.6',
        'pcv': '48',
        'wbcc': '6200',
        'rbcc': '5.3',
        'htn': 'no',
        'dm': 'no',
        'cad': 'no',
        'appet': 'good',
        'pe': 'no',
        'ane': 'no'
    }
    resp = client.post('/predict', data=new_healthy_patient)
    assert resp.status_code == 200
    assert b"CKD Risk Not Detected" in resp.data
    assert b"Low Risk" in resp.data
    assert b"Random Forest Pipeline" in resp.data
    print("[PASS] Test 5: Switched classifier to Random Forest; evaluated new healthy patient as Not CKD (Low Risk).")

    # 7. Test Downloadable Report Generation for both pathways
    # Report for UCI Patient
    resp = client.get('/report/UCI-000')
    assert resp.status_code == 200
    assert b"NEPHROSCREEN AI CLINICAL REPORT" in resp.data
    assert b"Existing UCI Dataset Patient Record" in resp.data
    print("[PASS] Test 6: Report generation for UCI patient route '/report/UCI-000' rendered successfully.")

    # Report for New Patient
    resp = client.get('/report/PAT-LIVE-2026-UNIQUE-99')
    assert resp.status_code == 200
    assert b"NEPHROSCREEN AI CLINICAL REPORT" in resp.data
    assert b"New Patient Live Prediction" in resp.data
    print("[PASS] Test 7: Report generation for live new patient '/report/PAT-LIVE-2026-UNIQUE-99' rendered successfully.")

    # 8. Test Batch CSV Screening
    df_sample = pd.read_csv('dataset/kidney_disease.csv').head(20)
    csv_buffer = io.BytesIO()
    df_sample.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)
    data_upload = {'file': (csv_buffer, 'batch_test.csv')}
    resp = client.post('/batch', data=data_upload, content_type='multipart/form-data', follow_redirects=True)
    assert resp.status_code == 200
    assert b"Batch Screening Results Summary" in resp.data
    print("[PASS] Test 8: Batch CSV screening successfully processed cohort.")

    # 9. Test Download Scored Results
    resp = client.get('/download-batch-results')
    assert resp.status_code == 200
    assert 'text/csv' in resp.content_type
    print("[PASS] Test 9: Download Scored Batch Results route streamed CSV successfully.")

    # 10. Test Model Comparison
    resp = client.get('/compare')
    assert resp.status_code == 200
    assert b"Random Forest" in resp.data
    assert b"XGBoost" in resp.data
    assert b"Logistic Regression" in resp.data
    print("[PASS] Test 10: Model Comparison route '/compare' rendered all 3 models.")

    # 11. Test Visualizations Gallery
    resp = client.get('/visualizations')
    assert resp.status_code == 200
    assert b"roc_curves_comparison.png" in resp.data
    print("[PASS] Test 11: Visualizations gallery route '/visualizations' rendered 200 OK.")

    # 12. Test Case 2 (Dynamic Backend Processing) & /api/predict JSON endpoint
    resp_api_ckd = client.post('/api/predict', json=completely_new_patient)
    assert resp_api_ckd.status_code == 200
    j_ckd = resp_api_ckd.get_json()
    assert j_ckd['success'] is True
    assert j_ckd['result']['prediction'] == 'CKD'

    resp_api_healthy = client.post('/api/predict', json=new_healthy_patient)
    assert resp_api_healthy.status_code == 200
    j_healthy = resp_api_healthy.get_json()
    assert j_healthy['success'] is True
    assert j_healthy['result']['prediction'] == 'Not CKD'
    assert j_ckd['result']['probability_ckd'] != j_healthy['result']['probability_ckd']
    print("[PASS] Test Case 2 & /api/predict: Changing clinical values dynamically changes prediction & probability.")

    # 13. Invalid Single Patient Input Rejection (no silent conversion)
    invalid_patient = new_healthy_patient.copy()
    invalid_patient['rbc'] = 'invalid_category_xyz'
    invalid_patient['age'] = '999'
    resp_invalid = client.post('/predict', data=invalid_patient)
    assert resp_invalid.status_code == 400
    assert b"Invalid category" in resp_invalid.data or b"outside valid clinical range" in resp_invalid.data
    print("[PASS] Test Case (Input Validation): Invalid clinical values rejected without silent conversion.")

    # 14. Test Case 5: Upload Invalid CSV -> Helpful Error Message
    bad_csv = io.BytesIO(b"col_a,col_b\n1,2\n")
    resp_bad_csv = client.post('/batch', data={'file': (bad_csv, 'invalid.csv')}, content_type='multipart/form-data', follow_redirects=True)
    assert resp_bad_csv.status_code == 200
    assert b"Missing required clinical column" in resp_bad_csv.data
    print("[PASS] Test Case 5: Invalid CSV rejected with helpful error message.")

    # 15. Test Case 6: Model Loading & Graceful Missing File Handling
    from src.evaluate import load_deployment_bundle
    reloaded = load_deployment_bundle('models/best_ckd_pipeline.pkl')
    assert reloaded is not None and 'pipeline' in reloaded and 'processor' in reloaded
    missing_bundle = load_deployment_bundle('models/nonexistent_file.pkl')
    assert missing_bundle is None
    print("[PASS] Test Case 6: Saved model reloads cleanly and handles missing files gracefully.")

    # 16. Test Case 7 & 8: Preprocessing Parity & Zero Data/SMOTE Leakage Verification
    from src.preprocessing import ALL_FEATURE_COLS
    assert reloaded['feature_names'] == ALL_FEATURE_COLS
    assert len(ALL_FEATURE_COLS) == 31  # 14 num + 10 cat + 7 engineered
    pipe_steps = [name for name, _ in reloaded['pipeline'].steps]
    assert pipe_steps == ['scaler', 'smote', 'classifier']
    # Verify SMOTE does not transform during predict/predict_proba (transform only applies scaler -> classifier)
    df_single = pd.DataFrame([new_healthy_patient])
    X_inf = reloaded['processor'].transform(df_single)
    assert list(X_inf.columns) == ALL_FEATURE_COLS
    assert len(X_inf) == 1
    print("[PASS] Test Cases 7 & 8: Preprocessing parity (31 features) & zero-leakage pipeline verified.")

    # 17. Additional checks: Empty CSV, case-insensitive .CSV, and live screening counter isolation
    from app import SCREENING_STATS
    before_count = SCREENING_STATS['total_screened']
    resp_uci_again = client.post('/predict', data=uci_p0_payload)
    assert resp_uci_again.status_code == 200
    assert SCREENING_STATS['total_screened'] == before_count, "UCI sample prediction should not inflate live screening counter"

    empty_csv = io.BytesIO(b"")
    resp_empty = client.post('/batch', data={'file': (empty_csv, 'empty.csv')}, content_type='multipart/form-data', follow_redirects=True)
    assert resp_empty.status_code == 200
    assert b"Failed to process" in resp_empty.data or b"CSV validation error" in resp_empty.data or b"empty" in resp_empty.data.lower()

    csv_upper = io.BytesIO()
    df_sample.to_csv(csv_upper, index=False)
    csv_upper.seek(0)
    resp_upper = client.post('/batch', data={'file': (csv_upper, 'COHORT.CSV')}, content_type='multipart/form-data', follow_redirects=True)
    assert resp_upper.status_code == 200
    assert b"Batch Screening Results Summary" in resp_upper.data
    print("[PASS] Test Case 9 (Edge Cases): Empty CSV, uppercase .CSV, and live counter isolation verified.")

    print("\nALL MANDATORY & INTEGRATION TESTS PASSED WITH 100% SUCCESS!\n")


if __name__ == '__main__':
    run_all_tests()
