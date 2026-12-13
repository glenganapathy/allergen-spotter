@echo off
rem Double-click to start Allergen Spotter. Close this window to stop it.
cd /d "%~dp0"
".venv\Scripts\python.exe" app\app.py
pause
