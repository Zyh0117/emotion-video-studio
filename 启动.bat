@echo off
chcp 65001 >nul
rem Start the local web UI (drag & drop + settings + subject box-selection).
set PYTHONUTF8=1
cd /d "%~dp0"
python -m studio webui
if errorlevel 1 pause
