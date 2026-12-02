"""
Creates the final deliverable ZIP archive excluding virtual environments and cache directories.
"""

import os
import zipfile

ZIP_NAME = "CKD_Risk_Prediction_Final_Deliverables.zip"
EXCLUDE_DIRS = {'.venv', '__pycache__', '.pytest_cache', '.git'}
EXCLUDE_EXTS = {'.pyc', '.rar'}


def make_final_zip():
    print(f"Creating {ZIP_NAME}...")
    with zipfile.ZipFile(ZIP_NAME, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk('.'):
            # Prune excluded directories in-place
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.startswith('.')]

            for f in files:
                if f == ZIP_NAME:
                    continue
                ext = os.path.splitext(f)[1]
                if ext in EXCLUDE_EXTS:
                    continue

                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, '.')
                z.write(full_path, rel_path)

    size_mb = os.path.getsize(ZIP_NAME) / (1024 * 1024)
    print(f"Successfully packaged {ZIP_NAME} ({size_mb:.2f} MB)")


if __name__ == '__main__':
    make_final_zip()
