# ========================================
# FairDiff-EHR Project Launcher (PowerShell)
# Starts both Backend (FastAPI) and Frontend (React/Vite)
# ========================================

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  FairDiff-EHR System Launcher" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Function to check if a command exists
function Test-Command {
    param($Command)
    try {
        if (Get-Command $Command -ErrorAction Stop) {
            return $true
        }
    }
    catch {
        return $false
    }
}

# Check if Python is installed
if (-not (Test-Command "python")) {
    Write-Host "[ERROR] Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Python 3.8+ from https://www.python.org/" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if Node.js is installed
if (-not (Test-Command "node")) {
    Write-Host "[ERROR] Node.js is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Node.js from https://nodejs.org/" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Display versions
Write-Host "[OK] Python found:" -ForegroundColor Green
python --version
Write-Host "[OK] Node.js found:" -ForegroundColor Green
node --version
Write-Host ""

# Check if frontend dependencies are installed
if (-not (Test-Path "synthetic-ehr-frontend\node_modules")) {
    Write-Host "[INFO] Installing frontend dependencies..." -ForegroundColor Yellow
    Set-Location synthetic-ehr-frontend
    npm install
    Set-Location ..
    Write-Host ""
}

# Check if Python dependencies are installed
Write-Host "[INFO] Checking Python dependencies..." -ForegroundColor Yellow
$fastapi = pip show fastapi 2>$null
if (-not $fastapi) {
    Write-Host "[INFO] Installing Python dependencies..." -ForegroundColor Yellow
    pip install -r requirements.txt
    Write-Host ""
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Starting Services..." -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Create logs directory if it doesn't exist
if (-not (Test-Path "logs")) {
    New-Item -ItemType Directory -Path "logs" | Out-Null
}

# Start Backend (FastAPI) in a new window
Write-Host "[1/2] Starting Backend API Server (Port 8000)..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "python api_server.py" -WindowStyle Normal

# Wait for backend to initialize
Write-Host "Waiting for backend to initialize..." -ForegroundColor Gray
Start-Sleep -Seconds 3

# Start Frontend (Vite) in a new window
Write-Host "[2/2] Starting Frontend Dev Server (Port 3000)..." -ForegroundColor Yellow
Set-Location synthetic-ehr-frontend
Start-Process powershell -ArgumentList "-NoExit", "-Command", "npm run dev" -WindowStyle Normal
Set-Location ..

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Services Started Successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Backend API:  " -NoNewline
Write-Host "http://localhost:8000" -ForegroundColor Cyan
Write-Host "API Docs:     " -NoNewline
Write-Host "http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host "Frontend UI:  " -NoNewline
Write-Host "http://localhost:3000" -ForegroundColor Cyan
Write-Host ""
Write-Host "Two new windows have been opened:" -ForegroundColor Yellow
Write-Host "  1. Backend Server (Python/FastAPI)" -ForegroundColor Gray
Write-Host "  2. Frontend Server (React/Vite)" -ForegroundColor Gray
Write-Host ""
Write-Host "Close those windows to stop the services." -ForegroundColor Yellow
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Opening Frontend in Browser..." -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Wait for frontend to start
Write-Host "Waiting for frontend to start..." -ForegroundColor Gray
Start-Sleep -Seconds 8

# Open browser
Start-Process "http://localhost:3000"

Write-Host ""
Write-Host "[SUCCESS] Project is now running!" -ForegroundColor Green
Write-Host ""
Write-Host "Press any key to exit this launcher window..." -ForegroundColor Yellow
Write-Host "(The services will continue running in their own windows)" -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
