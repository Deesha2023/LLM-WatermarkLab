#!/usr/bin/env bash
# One-command installer for Mac / Linux:  ./install.sh
set -e
echo "=== LLM-WatermarkLab installer ==="
python3 --version
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo
python check_setup.py
echo
echo "Done. To start the dashboard:   source venv/bin/activate && streamlit run app.py"
