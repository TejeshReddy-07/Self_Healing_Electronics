@echo off
REM Double-click to open the Results Explorer in your browser.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m streamlit run app.py
pause
