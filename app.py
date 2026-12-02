"""
Flask Web Application for Chronic Kidney Disease (CKD) Risk Prediction.
Supports:
1. Existing UCI Dataset Patient Selection & Prediction
2. New Patient Live Prediction (independent manual entry)
3. Batch CSV Screening
4. Model Comparison
5. Visualizations Gallery
6. Automated Clinical Report Generation
"""

import os
import io
import json
import uuid
import datetime
import pandas as pd
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, send_file, session, jsonify
)
from src.evaluate import (
    load_deployment_bundle, load_model_metrics,
    predict_patient_record, predict_batch_csv,
    validate_single_patient_input, validate_batch_dataframe
)
from src.preprocessing import NUMERICAL_COLS, CATEGORICAL_COLS

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'nephroscreen-ai-clinical-secret-key-2026')


@app.route('/robots.txt')
def robots():
    return """User-agent: *
Allow: /
""", 200, {'Content-Type': 'text/plain'}

# Load fitted model bundle and metrics at startup
BUNDLE = load_deployment_bundle('models/best_ckd_pipeline.pkl')
METRICS = load_model_metrics('models/all_models_metrics.json')

# Cache for single patient reports and live screening counters (excludes sample/training patients)
PATIENT_REPORTS = {}
SCREENING_STATS = {
    'total_screened': 0,
    'ckd_detected': 0,
    'not_ckd_detected': 0
}


def get_uci_dataset_records():
    """Load lightweight summaries of all 400 UCI patient records for dropdown selector."""
    csv_path = 'dataset/kidney_disease.csv'
    if not os.path.exists(csv_path):
        return []
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    records = []
    for idx, row in df.iterrows():
        raw_class = str(row.get('class', '')).strip().lower()
        clean_class = 'CKD' if ('ckd' in raw_class and 'not' not in raw_class) else ('Not CKD' if 'not' in raw_class else 'Unknown')
        p_id = int(row.get('id', idx)) if pd.notna(row.get('id')) else idx
        age_str = f"{float(row['age']):.0f}" if pd.notna(row.get('age')) else 'N/A'
        bp_str = f"{float(row['bp']):.0f}" if pd.notna(row.get('bp')) else 'N/A'
        sc_str = f"{float(row['sc']):.1f}" if pd.notna(row.get('sc')) else 'N/A'
        hemo_str = f"{float(row['hemo']):.1f}" if pd.notna(row.get('hemo')) else 'N/A'

        records.append({
            'id': p_id,
            'idx': idx,
            'label': f"Patient #{p_id:03d} (Age: {age_str}, BP: {bp_str}, S.Cr: {sc_str}, Hemo: {hemo_str} | Recorded: {clean_class})",
            'age': age_str,
            'bp': bp_str,
            'sc': sc_str,
            'hemo': hemo_str,
            'original_class': clean_class
        })
    return records


def get_uci_patient_full(patient_id):
    """
    Fetch complete 24 clinical parameters for an existing UCI patient.
    Excludes the original target column from input features.
    """
    csv_path = 'dataset/kidney_disease.csv'
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    matched = df[df['id'] == patient_id] if 'id' in df.columns else pd.DataFrame()
    if matched.empty:
        if 0 <= patient_id < len(df):
            row = df.iloc[patient_id]
        else:
            return None
    else:
        row = matched.iloc[0]

    raw_class = str(row.get('class', '')).strip().lower()
    clean_class = 'CKD' if ('ckd' in raw_class and 'not' not in raw_class) else ('Not CKD' if 'not' in raw_class else 'Unknown')

    processor = BUNDLE['processor'] if BUNDLE else None
    patient_fields = {}

    for col in NUMERICAL_COLS:
        val = row.get(col)
        default_num = float(processor.numerical_medians.get(col, 0.0)) if processor else 0.0
        if pd.isna(val) or val is None or str(val).strip() == '':
            patient_fields[col] = default_num
        else:
            try:
                patient_fields[col] = float(val)
            except ValueError:
                patient_fields[col] = default_num

    from src.preprocessing import CATEGORICAL_MAPPINGS
    for col in CATEGORICAL_COLS:
        val = row.get(col)
        inv_map = {v: k for k, v in CATEGORICAL_MAPPINGS[col].items()}
        mode_int = processor.categorical_modes.get(col, 0) if processor else 0
        default_cat = inv_map.get(mode_int, inv_map.get(0, 'no'))
        if pd.isna(val) or val is None:
            patient_fields[col] = default_cat
        else:
            s = str(val).strip().lower().replace('\t', '')
            if s in CATEGORICAL_MAPPINGS[col]:
                patient_fields[col] = s
            else:
                patient_fields[col] = default_cat

    # Format specific gravity and ordinals for clean UI matching
    sg_num = patient_fields.get('sg', 1.020)
    # round to closest standard sg step
    valid_sgs = [1.005, 1.010, 1.015, 1.020, 1.025]
    closest_sg = min(valid_sgs, key=lambda x: abs(x - sg_num))
    patient_fields['sg'] = f"{closest_sg:.3f}"
    patient_fields['al'] = str(int(round(float(patient_fields.get('al', 0)))))
    patient_fields['su'] = str(int(round(float(patient_fields.get('su', 0)))))

    return {
        'patient_id': patient_id,
        'clinical_parameters': patient_fields,
        'original_diagnosis': clean_class
    }


@app.route('/')
def index():
    """Home Dashboard with project overview, objectives, and model performance."""
    best_name = BUNDLE.get('model_name', 'XGBoost') if BUNDLE else 'Unavailable'
    best_metrics = METRICS.get(best_name, {}).get('test', {})
    cv_mean = METRICS.get(best_name, {}).get('cv_auc_mean', 0.0)
    cv_std = METRICS.get(best_name, {}).get('cv_auc_std', 0.0)

    return render_template(
        'index.html',
        best_model_name=best_name,
        best_metrics=best_metrics,
        cv_mean=cv_mean,
        cv_std=cv_std,
        all_metrics=METRICS,
        screening_stats=SCREENING_STATS,
        model_loaded=(BUNDLE is not None)
    )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint for real-time single-patient CKD risk prediction."""
    if BUNDLE is None:
        return jsonify({'success': False, 'errors': ['Saved ML model bundle is not loaded.']}), 503

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({'success': False, 'errors': ['Invalid or missing JSON payload.']}), 400

    patient_data, errors = validate_single_patient_input(payload)
    if errors:
        return jsonify({'success': False, 'errors': errors}), 400

    model_choice = payload.get('model_choice', BUNDLE.get('model_name', 'XGBoost'))
    try:
        result = predict_patient_record(
            patient_data,
            bundle=BUNDLE,
            model_name_override=model_choice
        )
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        SCREENING_STATS['total_screened'] += 1
        if result['is_ckd']:
            SCREENING_STATS['ckd_detected'] += 1
        else:
            SCREENING_STATS['not_ckd_detected'] += 1

        return jsonify({
            'success': True,
            'timestamp': timestamp,
            'result': result
        })
    except Exception as e:
        app.logger.exception("Unexpected error in /api/predict: %s", e)
        return jsonify({'success': False, 'errors': ['An unexpected internal error occurred while processing the prediction.']}), 500


@app.route('/api/uci-patient/<int:patient_id>')
def api_uci_patient(patient_id):
    """API endpoint providing instant JSON payload for an existing UCI patient record."""
    data = get_uci_patient_full(patient_id)
    if not data:
        return jsonify({'success': False, 'message': 'Patient record not found'}), 404
    return jsonify({
        'success': True,
        'patient_id': data['patient_id'],
        'clinical_parameters': data['clinical_parameters'],
        'original_diagnosis': data['original_diagnosis']
    })


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """
    Dual-Mode Single Patient Prediction:
    Mode A: Existing UCI Dataset Patient Record (auto-populated, reviewable, editable)
    Mode B: New Patient Live Prediction (independent manual entry)
    """
    uci_records = get_uci_dataset_records()
    best_model_name = BUNDLE.get('model_name', 'XGBoost') if BUNDLE else 'Unavailable'
    available_models = (list(BUNDLE.get('all_pipelines', {}).keys()) if BUNDLE else []) or ['XGBoost', 'Random Forest', 'Logistic Regression']

    if request.method == 'POST':
        try:
            prediction_mode = request.form.get('prediction_mode', 'new_patient')
            model_choice = request.form.get('model_choice', best_model_name)
            uci_patient_id = request.form.get('uci_patient_id', '').strip()
            new_patient_custom_id = request.form.get('custom_patient_id', '').strip()

            if BUNDLE is None:
                flash("Saved ML model bundle is missing or incompatible. Please run training first.", "error")
                return render_template(
                    'predict.html',
                    values=request.form,
                    uci_records=uci_records,
                    active_tab=prediction_mode,
                    available_models=available_models,
                    selected_model=model_choice
                ), 503

            # Strictly extract and validate all 24 clinical parameters
            # Notice: The original CKD target is NEVER extracted or passed as an input feature!
            patient_data, validation_errors = validate_single_patient_input(request.form)
            if validation_errors:
                for err in validation_errors[:5]:
                    flash(err, "error")
                return render_template(
                    'predict.html',
                    values=request.form,
                    uci_records=uci_records,
                    active_tab=prediction_mode,
                    selected_uci_id=uci_patient_id,
                    available_models=available_models,
                    selected_model=model_choice
                ), 400

            # Execute Prediction through fitted pipeline and specified model
            result = predict_patient_record(
                patient_data,
                bundle=BUNDLE,
                model_name_override=model_choice
            )
            timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            # Metadata configuration depending on prediction mode
            if prediction_mode == 'uci_patient' and uci_patient_id != '':
                try:
                    pid_int = int(uci_patient_id)
                    uci_full = get_uci_patient_full(pid_int)
                    original_diagnosis = uci_full['original_diagnosis'] if uci_full else 'Unknown'
                except Exception:
                    original_diagnosis = 'Unknown'

                patient_label = f"UCI Dataset Patient #{int(uci_patient_id):03d}"
                patient_ref_id = f"UCI-{int(uci_patient_id):03d}"
                mode_title = "Existing UCI Dataset Patient Record"
            else:
                original_diagnosis = "Not Applicable (Completely New Patient Record)"
                rand_id = uuid.uuid4().hex[:8].upper()
                patient_ref_id = f"NEW-{rand_id}" if not new_patient_custom_id else new_patient_custom_id
                patient_label = f"Live Patient: {patient_ref_id}"
                mode_title = "New Patient Live Prediction"

                # Count genuine live new-patient screenings (do not count sample UCI records)
                SCREENING_STATS['total_screened'] += 1
                if result['is_ckd']:
                    SCREENING_STATS['ckd_detected'] += 1
                else:
                    SCREENING_STATS['not_ckd_detected'] += 1

            report_entry = {
                'patient_id': patient_ref_id,
                'patient_label': patient_label,
                'prediction_mode': mode_title,
                'original_diagnosis': original_diagnosis,
                'patient': patient_data,
                'result': result,
                'timestamp': timestamp
            }
            PATIENT_REPORTS[patient_ref_id] = report_entry

            return render_template(
                'predict_result.html',
                patient_id=patient_ref_id,
                patient_label=patient_label,
                prediction_mode=mode_title,
                original_diagnosis=original_diagnosis,
                patient=patient_data,
                result=result,
                timestamp=timestamp
            )

        except Exception as e:
            app.logger.exception("Unexpected error in /predict: %s", e)
            flash("An unexpected error occurred while processing the clinical assessment. Please verify your inputs and try again.", "error")
            return render_template(
                'predict.html',
                values=request.form,
                uci_records=uci_records,
                active_tab='new_patient',
                available_models=available_models,
                selected_model=best_model_name
            ), 500

    # GET Request: default to New Patient Live Prediction (Option B) unless uci_id is specified
    initial_values = None
    initial_uci_id = request.args.get('uci_id')
    active_tab = request.args.get('mode', 'uci_patient' if initial_uci_id else 'new_patient')
    initial_diagnosis = None

    if initial_uci_id is not None:
        try:
            pid = int(initial_uci_id)
            patient_record = get_uci_patient_full(pid)
            if patient_record:
                initial_values = patient_record['clinical_parameters']
                initial_diagnosis = patient_record['original_diagnosis']
        except Exception:
            initial_values = None

    return render_template(
        'predict.html',
        values=initial_values,
        uci_records=uci_records,
        active_tab=active_tab,
        selected_uci_id=initial_uci_id,
        initial_diagnosis=initial_diagnosis,
        available_models=available_models,
        selected_model=best_model_name
    )


@app.route('/batch', methods=['GET', 'POST'])
def batch():
    """Cohort-scale Batch CSV Screening."""
    batch_summary = None
    preview_rows = None

    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file selected for upload.", "error")
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash("Please choose a valid CSV file.", "error")
            return redirect(request.url)

        if not file.filename.lower().endswith('.csv'):
            flash("Invalid file format. Please upload a .csv spreadsheet.", "error")
            return redirect(request.url)

        try:
            if BUNDLE is None:
                flash("Saved ML model bundle is missing or incompatible. Please run training first.", "error")
                return redirect(request.url)

            df_upload = pd.read_csv(file)
            df_clean, val_info = validate_batch_dataframe(df_upload)

            # Run batch prediction using saved pipeline (no SMOTE, no retraining)
            df_scored = predict_batch_csv(df_clean, BUNDLE)

            # Store in temp file for download
            temp_path = os.path.join('models', 'last_batch_scored.csv')
            df_scored.to_csv(temp_path, index=False)
            session['has_batch'] = True

            total = len(df_scored)
            ckd_count = int((df_scored['CKD_Prediction'] == 'CKD').sum())
            notckd_count = total - ckd_count
            high_risk = int((df_scored['CKD_Probability'] >= 75.0).sum())

            # Update live screening statistics
            SCREENING_STATS['total_screened'] += total
            SCREENING_STATS['ckd_detected'] += ckd_count
            SCREENING_STATS['not_ckd_detected'] += notckd_count

            batch_summary = {
                'total': total,
                'ckd_count': ckd_count,
                'notckd_count': notckd_count,
                'high_risk_count': high_risk,
                'imputed_cells': val_info['imputed_missing_cells']
            }
            preview_rows = df_scored.head(50).to_dict(orient='records')
            msg = f"Batch analysis complete: {total} patient records evaluated."
            if val_info['imputed_missing_cells'] > 0:
                msg += f" ({val_info['imputed_missing_cells']} missing cells imputed using fitted training statistics.)"
            flash(msg, "success")

        except ValueError as ve:
            flash(f"CSV validation error: {str(ve)}", "error")
            return redirect(request.url)
        except Exception as e:
            app.logger.exception("Unexpected error in /batch: %s", e)
            flash("Failed to process the uploaded CSV file. Please verify the file encoding and structure.", "error")
            return redirect(request.url)

    return render_template('batch.html', batch_summary=batch_summary, preview_rows=preview_rows)


@app.route('/download-sample-csv')
def download_sample_csv():
    """Provide downloadable sample patient CSV for batch screening evaluation."""
    sample_path = 'dataset/kidney_disease.csv'
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path).head(25)
        if 'class' in df.columns:
            df = df.drop(columns=['class'])
        if 'classification' in df.columns:
            df = df.drop(columns=['classification'])

        buffer = io.StringIO()
        df.to_csv(buffer, index=False)
        buffer.seek(0)
        return send_file(
            io.BytesIO(buffer.getvalue().encode('utf-8')),
            mimetype='text/csv',
            as_attachment=True,
            download_name='ckd_patient_sample_batch.csv'
        )
    flash("Sample dataset file not found.", "error")
    return redirect(url_for('batch'))


@app.route('/download-batch-results')
def download_batch_results():
    """Stream scored batch CSV results to the user."""
    temp_path = os.path.join('models', 'last_batch_scored.csv')
    if os.path.exists(temp_path):
        return send_file(
            temp_path,
            mimetype='text/csv',
            as_attachment=True,
            download_name='ckd_screened_cohort_results.csv'
        )
    flash("No recent batch results found to download.", "error")
    return redirect(url_for('batch'))


@app.route('/compare')
def compare():
    """Model Comparison View with actual metrics and confusion matrices."""
    best_name = BUNDLE.get('model_name', 'XGBoost') if BUNDLE else 'XGBoost'
    return render_template(
        'compare.html',
        metrics=METRICS,
        best_model_name=best_name
    )


@app.route('/visualizations')
def visualizations():
    """Display comprehensive Exploratory Data Analysis & Evaluation Gallery."""
    return render_template('visualizations.html')


@app.route('/report/<patient_id>')
def download_report(patient_id):
    """Generate printable HTML clinical report for a patient assessment."""
    report = PATIENT_REPORTS.get(patient_id)
    if not report:
        flash("Patient assessment record expired or not found.", "error")
        return redirect(url_for('predict'))

    return render_template(
        'report_template.html',
        patient_id=patient_id,
        patient_label=report.get('patient_label', f"Patient {patient_id}"),
        prediction_mode=report.get('prediction_mode', 'Single Patient Assessment'),
        original_diagnosis=report.get('original_diagnosis', 'N/A'),
        patient=report['patient'],
        result=report['result'],
        report_date=report['timestamp']
    )


if __name__ == '__main__':
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting NephroScreen AI Flask Server on http://{host}:{port} ...")
    app.run(host=host, port=port, debug=False)
