@echo off
REM ============================================================
REM  RL Sepsis Treatment - run / resume the full pipeline
REM
REM  Double-click to run every step on the real MIMIC-IV + eICU data:
REM    cohort -> EDA -> features -> GRU pre-training -> clinician and
REM    dead-end models -> all policies (5 seeds) -> evaluation -> TOPSIS report
REM
REM  If a step fails, fix it and double-click again: it resumes.
REM  Keep this window open. The PC is kept awake while it runs.
REM ============================================================

title RL Sepsis Treatment - Pipeline
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8

if not exist ".venv\Scripts\python.exe" (
    echo Python environment .venv not found in %CD%
    pause
    exit /b 1
)

".venv\Scripts\python.exe" run_pipeline.py %*
set RC=%ERRORLEVEL%
echo.
if %RC% neq 0 (
    echo ============================================================
    echo  STOPPED - see results\full\pipeline_logs\ for the log.
    echo  Double-click START_PIPELINE.bat again to resume.
    echo ============================================================
) else (
    echo ============================================================
    echo  FINISHED
    echo   Report  : results\full\REPORT.md
    echo   Paper   : paper\full\
    echo   Models  : models\full\
    echo ============================================================
)
pause
