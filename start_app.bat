@echo off
cd /d "%~dpO"
python -m streamlit run prediction.py
pause
