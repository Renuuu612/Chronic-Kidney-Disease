"""
Automated Playwright Screenshot Capturing Script.
Captures high-resolution, full-page screenshots of all NephroScreen AI web pages.
"""

import os
import time
import threading
import pandas as pd
from app import app, PATIENT_REPORTS
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright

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


def capture_all():
    print("[SCREENSHOTS] Starting local background Flask server on port 5005...")
    server = ServerThread(app, port=5005)
    server.start()
    time.sleep(2)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={'width': 1280, 'height': 900})
        page = context.new_page()

        # 1. Home Dashboard
        print("[SCREENSHOTS] Capturing 01_home_dashboard.png...")
        page.goto('http://127.0.0.1:5005/')
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '01_home_dashboard.png'), full_page=True)

        # 2. Single Prediction Form (Dual-Mode Interface: Option A & Option B)
        print("[SCREENSHOTS] Capturing 02_single_prediction_form.png...")
        page.goto('http://127.0.0.1:5005/predict')
        page.wait_for_load_state('networkidle')
        # Select an existing UCI patient from dropdown
        page.select_option('#uci_patient_select', '0')
        page.evaluate("loadSelectedUciPatient(0)")
        page.wait_for_timeout(500)
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '02_single_prediction_form.png'), full_page=True)

        # 3. Single Prediction Result
        print("[SCREENSHOTS] Capturing 03_prediction_result.png...")
        page.click("#btn_submit_prediction")
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '03_prediction_result.png'), full_page=True)
        report_href = page.get_attribute("a:has-text('Download Official Clinical Report')", "href")

        # 4. Model Comparison
        print("[SCREENSHOTS] Capturing 04_model_comparison.png...")
        page.goto('http://127.0.0.1:5005/compare')
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '04_model_comparison.png'), full_page=True)

        # 5. Visualizations Gallery
        print("[SCREENSHOTS] Capturing 05_visualizations_gallery.png...")
        page.goto('http://127.0.0.1:5005/visualizations')
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '05_visualizations_gallery.png'), full_page=False)

        # 6. Batch CSV Screening
        print("[SCREENSHOTS] Capturing 06_batch_screening.png...")
        page.goto('http://127.0.0.1:5005/batch')
        page.wait_for_load_state('networkidle')
        sample_csv = os.path.abspath('dataset/kidney_disease.csv')
        page.set_input_files('#file_input', sample_csv)
        page.click("button:has-text('Execute Batch Prediction Pipeline')")
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '06_batch_screening.png'), full_page=True)

        # 7. Clinical Report
        print("[SCREENSHOTS] Capturing 07_clinical_report.png...")
        if report_href:
            page.goto('http://127.0.0.1:5005' + report_href)
        else:
            page.goto('http://127.0.0.1:5005/report/UCI-000')
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '07_clinical_report.png'), full_page=True)
        page.wait_for_load_state('networkidle')
        page.screenshot(path=os.path.join(SCREENSHOTS_DIR, '07_clinical_report.png'), full_page=True)

        browser.close()

    server.shutdown()
    print("[SCREENSHOTS] All 7 screenshots captured successfully!")


if __name__ == '__main__':
    capture_all()
