@echo off
REM ========================================
REM FairDiff-EHR Project Stopper
REM Stops both Backend and Frontend services
REM ========================================

echo.
echo ========================================
echo   Stopping FairDiff-EHR Services
echo ========================================
echo.

REM Kill Python processes running api_server.py
echo [1/2] Stopping Backend API Server...
for /f "tokens=2" %%a in ('tasklist ^| findstr /i "python.exe"') do (
    taskkill /F /PID %%a >nul 2>&1
)

REM Kill Node processes (Vite dev server)
echo [2/2] Stopping Frontend Dev Server...
for /f "tokens=2" %%a in ('tasklist ^| findstr /i "node.exe"') do (
    taskkill /F /PID %%a >nul 2>&1
)

echo.
echo ========================================
echo   Services Stopped Successfully!
echo ========================================
echo.
echo All FairDiff-EHR services have been stopped.
echo.
pause
