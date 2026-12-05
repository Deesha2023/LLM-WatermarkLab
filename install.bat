@echo off
REM One-click installer for Windows. Double-click this file.
echo === LLM-WatermarkLab installer ===
python --version || (echo Python is not installed. Get it from https://www.python.org/downloads/ and tick "Add Python to PATH". & pause & exit /b 1)
if not exist venv ( python -m venv venv )
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 ( echo. & echo Install failed - see the message above. & pause & exit /b 1 )
echo.
python check_setup.py
echo.
echo Done. To start the dashboard:   venv\Scripts\activate  then  streamlit run app.py
pause
