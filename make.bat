@echo off
chcp 65001 >nul
rem Drag a video onto this file: analyse it and open the observation deck.
set PYTHONUTF8=1
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: drag a video file onto this icon.
  pause
  exit /b 1
)
python -m studio run "%~1" --yes --open
pause
