"""
Automated Screenshot Capture Script for NephroScreen AI Web Application.
Uses local Headless Chrome to capture high-definition application screenshots
for embedding inside the 30-40 page comprehensive internship report.
"""

import os
import time
import subprocess
import threading
from app import app, PATIENT_REPORTS
from werkzeug.serving import make_server

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
SCREENSHOTS_DIR = os.path.abspath("screenshots")
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)


class ServerThread(threading.Thread):
    def __init__(self, app, port=5005):
        super().__init__()
        self.server = make_server('127.0.0.1', port, app)
        self.ctx = app.app_context()
        self.ctx.push()

    def run(self):
        self.server.serve_forever()

    def shutdown(self):
        self.server.shutdown()


def capture_screenshots():
    print("[SCREENSHOTS] Starting local background Flask server on port 5005...")
    server = ServerThread(app, port=5005)
    server.start()
    time.sleep(2)

    # Pre-populate a patient assessment report so /report/<id> can be captured
    client = app.test_client()
    ckd_payload = {
        'age': '64', 'bp': '150', 'sg': '1.010', 'al': '3', 'su': '2',
        'rbc': 'abnormal', 'pc': 'abnormal', 'pcc': 'present', 'ba': 'present',
        'bgr': '185', 'bu': '85', 'sc': '3.8', 'sod': '130', 'pot': '5.4',
        'hemo': '9.5', 'pcv': '28', 'wbcc': '11500', 'rbcc': '3.4',
        'htn': 'yes', 'dm': 'yes', 'cad': 'yes', 'appet': 'poor', 'pe': 'yes', 'ane': 'yes'
    }
    client.post('/predict', data=ckd_payload)
    latest_id = list(PATIENT_REPORTS.keys())[-1]

    # Also post a batch test so batch table is populated
    sample_df = pd.read_csv('dataset/kidney_disease.csv').head(15) if os.path.exists('dataset/kidney_disease.csv') else None
    if sample_df is not None:
        import io
        buf = io.BytesIO()
        sample_df.to_csv(buf, index=False)
        buf.seek(0)
        client.post('/batch', data={'file': (buf, 'batch_sample.csv')}, content_type='multipart/form-data')

    targets = [
        ('01_home_dashboard.png', 'http://127.0.0.1:5005/'),
        ('02_single_prediction_form.png', 'http://127.0.0.1:5005/predict'),
        ('03_model_comparison.png', 'http://127.0.0.1:5005/compare'),
        ('04_visualizations_gallery.png', 'http://127.0.0.1:5005/visualizations'),
        ('05_batch_screening.png', 'http://127.0.0.1:5005/batch'),
        ('06_clinical_report.png', f'http://127.0.0.1:5005/report/{latest_id}')
    ]

    for filename, url in targets:
        dest = os.path.join(SCREENSHOTS_DIR, filename)
        cmd = [
            CHROME_PATH,
            '--headless=new',
            '--disable-gpu',
            '--no-sandbox',
            '--window-size=1280,960',
            f'--screenshot={dest}',
            url
        ]
        try:
            print(f"[SCREENSHOTS] Capturing {filename} from {url}...")
            subprocess.run(cmd, timeout=15, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if os.path.exists(dest):
                print(f"[SCREENSHOTS] Success: {filename} ({os.path.getsize(dest)} bytes)")
        except Exception as e:
            print(f"[SCREENSHOTS] Error capturing {filename}: {e}")

    server.shutdown()
    print("[SCREENSHOTS] Server stopped. All screenshots captured!")


if __name__ == '__main__':
    import pandas as pd
    capture_screenshots()
