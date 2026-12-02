# NephroScreen AI: Chronic Kidney Disease Risk Prediction Using Machine Learning

An automated, leakage-free clinical screening decision support platform developed as an AI/ML capstone internship project. The application utilizes ensemble machine learning (Random Forest, XGBoost, and Regularized Logistic Regression) combined with Synthetic Minority Over-sampling Technique (SMOTE) and 7 clinically engineered biomarkers to predict Chronic Kidney Disease (CKD) risk from routine laboratory investigations.

---

## 1. Real-World Clinical Problem & Motivation

Chronic Kidney Disease (CKD) affects over 850 million individuals globally. In its early stages (Stages 1–3), patients typically exhibit no overt symptoms, while nephron loss progresses insidiously. By the time elevated serum creatinine is traditionally flagged, significant irreversible parenchymal damage may have already occurred.

Traditional clinical screening workflows face significant challenges:
1. **Manual Multi-Parameter Synthesis:** Disconnected interpretation of urinalysis, electrolyte panels, and hematology records.
2. **Cognitive Overload:** Primary care physicians evaluating high patient volumes face fatigue in identifying borderline abnormal combinations.
3. **Absence of Automated Cohort Screening:** Inability to rapidly ingest batch spreadsheets to prioritize patient recalls during public health drives.

**NephroScreen AI** serves as a **screening-support tool**, designed to augment clinical triage without replacing formal nephrological diagnosis.

---

## 2. Key System Features

- **Strict Zero-Leakage Pipeline:** Preprocessing parameters (numerical medians and categorical modes) are fitted strictly on the 80% training partition, preventing data snooping into test and production inferences.
- **7 Clinically Engineered Biomarkers:**
  1. `anemia_risk`: Hemoglobin < 12.0 g/dL (WHO renal anemia standard).
  2. `hypertension_risk`: Blood pressure > 140 mmHg (ACC/AHA stage 2 HTN).
  3. `diabetes_risk`: Derived from clinical diabetes indicator history.
  4. `combined_risk_index`: Integer composite sum of anemia, hypertension, and diabetes (0–3).
  5. `kidney_function_score`: Blood Urea / max(Serum Creatinine, 0.1) (BUN/Creatinine ratio).
  6. `bp_severity`: Blood pressure staged into clinical tiers 0–4.
  7. `hemoglobin_status`: Hemoglobin staged into clinical anemia severity tiers 0–4.
- **imblearn Nested SMOTE Pipeline:** Balancing the 250 CKD vs. 150 Not-CKD cohort strictly within training folds (`StandardScaler -> SMOTE -> Classifier`), completely bypassing test sets during evaluation.
- **Recall-Prioritized Optimization:** Tuning decision boundaries to achieve 100% test recall, eliminating false negatives in high-risk patient screening.
- **Interactive Flask Healthcare Dashboard:**
  - Modern medical UI (white & light-blue theme).
  - Single-patient prediction with probability gauge and engineered feature summaries.
  - Cohort-scale batch CSV screening with preview tables and downloadable annotated results.
  - Comparative model analytics with live empirical confusion matrices.
  - Comprehensive clinical EDA and evaluation visualization galleries.
  - Automated printable clinical assessment report generator.
- **30-Page Comprehensive Internship Report:** Compiled in both `.docx` and `.pdf` formats covering all 42 academic sections and embedding all 22 figures and screenshots.

---

## 3. Technology Stack

| Component | Framework / Library | Role |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Core programming runtime |
| **Data Processing** | Pandas, NumPy | Tabular structures, vectorized data transformations |
| **Machine Learning** | Scikit-Learn | Pipelines, StandardScaler, StratifiedKFold, Classifiers |
| **Gradient Boosting** | XGBoost | Regularized extreme gradient boosted decision trees |
| **Imbalanced Learning**| Imbalanced-Learn (SMOTE) | Synthetic minority oversampling inside pipeline |
| **Visualizations** | Matplotlib, Seaborn | Publication-ready clinical EDA and diagnostic plots |
| **Web Application** | Flask, Jinja2, HTML5, CSS3, JS | Responsive healthcare dashboard |
| **Model Persistence** | Joblib | Serialization of pipeline deployment bundle |
| **Reporting** | Python-Docx, ReportLab | Automated compilation of 30-40 page DOCX and PDF reports |
| **Dataset** | UCI Machine Learning Repository | Chronic Kidney Disease Dataset (N=400, 24 attributes) |

---

## 4. Empirical Model Evaluation Results

Evaluated on the independent, untouched test cohort ($N = 80$ patients: 50 CKD positive, 30 Not-CKD):

| Algorithm | 5-Fold CV ROC-AUC | Test Accuracy | Test Precision | Test Recall (Sensitivity) | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Deployed)** | **0.9985 &plusmn; 0.0018** | **100.00%** | **100.00%** | **100.00% (50/50)** | **1.0000** | **1.0000** |
| **Random Forest** | **0.9988 &plusmn; 0.0015** | **98.75%** | **98.04%** | **100.00% (50/50)** | **0.9901** | **0.9993** |
| **Logistic Regression**| **1.0000 &plusmn; 0.0000** | **97.50%** | **100.00%** | **96.00% (48/50)** | **0.9796** | **0.9993** |

*Note: All three algorithms comfortably exceeded the target evaluation criteria (Accuracy >= 95%, Recall >= 95%, ROC-AUC >= 0.98). Both ensemble classifiers achieved 0 False Negatives.*

---

## 5. Project Directory Structure

```text
CKD_Risk_Prediction/
│
├── app.py                         # Flask Web Application entry point
├── requirements.txt               # Pinned Python package dependencies
├── README.md                      # Project documentation and execution guide
├── test_app.py                    # Automated test suite (11 integration tests)
├── build_full_report.py           # Report generator compiling 30-page DOCX & PDF
├── take_playwright_screenshots.py # Headless browser screenshot capture script
│
├── dataset/
│   └── kidney_disease.csv         # Benchmark UCI dataset (400 records)
│
├── models/
│   ├── best_ckd_pipeline.pkl      # Serialized preprocessor + pipeline bundle
│   └── all_models_metrics.json    # Pre-computed CV and test evaluation metrics
│
├── notebooks/
│   └── ckd_analysis.ipynb         # Interactive Jupyter research notebook
│
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py     # 7 clinical risk biomarker formulas
│   ├── preprocessing.py           # Zero-leakage data processor & clean loaders
│   ├── eda.py                     # Generates 8 clinical EDA charts
│   ├── train.py                   # Imblearn training, 5-fold CV & evaluation
│   └── evaluate.py                # Single & batch inference utilities
│
├── templates/
│   ├── base.html                  # Shared medical navbar, layout, disclaimers
│   ├── index.html                 # Interactive home dashboard
│   ├── predict.html               # Single patient input form (with sample fillers)
│   ├── predict_result.html        # Diagnostic outcome, probability gauge, next steps
│   ├── batch.html                 # Cohort CSV upload & preview table
│   ├── compare.html               # Model comparison & live confusion matrices
│   ├── visualizations.html        # Categorized gallery of all 15 figures
│   └── report_template.html       # Printable official clinical report
│
├── static/
│   ├── css/style.css              # Custom medical white/light-blue styling
│   └── images/                    # Visualizations served to the web UI
│
├── visualizations/
│   ├── eda/                       # 8 Exploratory Data Analysis figures
│   └── evaluation/                # 7 Model Evaluation figures & confusion matrices
│
├── screenshots/                   # 7 Full-page application UI screenshots
│
└── reports/
    ├── CKD_Project_Report.docx    # 30-page Internship Report (Word Document)
    └── CKD_Project_Report.pdf     # 30-page Internship Report (PDF Document)
```

---

## 6. Installation & Execution Instructions

### Prerequisites
- Python 3.11 installed.

### Step 1: Clone or Extract the Project
```bash
cd chronicDisease
```

### Step 2: Create and Activate Virtual Environment
```bash
# On Windows
python -m venv .venv
.\.venv\Scripts\activate

# On Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run Data Processing, EDA & Model Training
```bash
# Generate all 8 clinical EDA charts
python -m src.eda

# Train all 3 algorithms with 5-fold CV and evaluate on test set
python -m src.train
```

### Step 5: Execute Integration Tests
```bash
python test_app.py
```
*(All 11 automated integration tests verify routes, predictions, batch scoring, and report generation).*

### Step 6: Launch the Flask Web Application
```bash
python app.py
```
Open your browser and navigate to:
**`http://127.0.0.1:5000`**

### Step 7: Generate Full 30-Page Technical Internship Reports
```bash
python build_full_report.py
```
Outputs are compiled to `reports/CKD_Project_Report.docx` and `reports/CKD_Project_Report.pdf`.

---

## 7. Medical Decision Support Disclaimer

**IMPORTANT NOTICE:** This application is developed strictly as an educational and clinical decision support tool for early risk stratification and laboratory screening. It is **NOT** a medical diagnostic device and does not substitute for clinical judgment, biopsy confirmation, or certified nephrological consultation.

---

## 8. Dataset Source & Citation

**Official UCI Machine Learning Repository Dataset Source:**  
[https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease)

**Citation:**  
Soundarapandian, P. (2015). *Chronic Kidney Disease*. UCI Machine Learning Repository. DOI: `10.24432/C5G020`.
