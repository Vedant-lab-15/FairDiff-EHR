@echo off
REM ========================================
REM FairDiff-EHR Project Launcher
REM Starts both Backend (FastAPI) and Frontend (React/Vite)
REM ========================================

echo.
echo ========================================
echo   FairDiff-EHR System Launcher
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

REM Check if Node.js is installed
node --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not in PATH
    echo Please install Node.js from https://nodejs.org/
    pause
    exit /b 1
)

echo [OK] Python found: 
python --version
echo [OK] Node.js found: 
node --version
echo.

REM Check if frontend dependencies are installed
if not exist "synthetic-ehr-frontend\node_modules" (
    echo [INFO] Installing frontend dependencies...
    cd synthetic-ehr-frontend
    call npm install
    cd ..
    echo.
)

REM Check if Python dependencies are installed
echo [INFO] Checking Python dependencies...
pip show fastapi >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing Python dependencies...
    pip install -r requirements.txt
    echo.
)

echo ========================================
echo   Starting Services...
echo ========================================
echo.

REM Create a temporary directory for logs
if not exist "logs" mkdir logs

REM Start Backend (FastAPI) in a new window
echo [1/2] Starting Backend API Server (Port 8000)...
start "FairDiff-EHR Backend" cmd /k "python api_server.py"

REM Wait a moment for backend to initialize
timeout /t 3 /nobreak >nul

REM Start Frontend (Vite) in a new window
echo [2/2] Starting Frontend Dev Server (Port 3000)...
cd synthetic-ehr-frontend
start "FairDiff-EHR Frontend" cmd /k "npm run dev"
cd ..

echo.
echo ========================================
echo   Services Started Successfully!
echo ========================================
echo.
echo Backend API:  http://localhost:8000
echo API Docs:     http://localhost:8000/docs
echo Frontend UI:  http://localhost:3000
echo.
echo Two new windows have been opened:
echo   1. Backend Server (Python/FastAPI)
echo   2. Frontend Server (React/Vite)
echo.
echo Close those windows to stop the services.
echo.
echo ========================================
echo   Opening Frontend in Browser...
echo ========================================
echo.

REM Wait for frontend to start (usually takes 5-10 seconds)
timeout /t 8 /nobreak >nul

REM Open browser
start http://localhost:3000

echo.
echo [SUCCESS] Project is now running!
echo.
echo Press any key to exit this launcher window...
echo (The services will continue running in their own windows)
pause >nul
