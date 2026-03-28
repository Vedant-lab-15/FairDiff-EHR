# ========================================
# FairDiff-EHR Project Stopper (PowerShell)
# Stops both Backend and Frontend services
# ========================================

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Stopping FairDiff-EHR Services" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Stop Python processes (Backend)
Write-Host "[1/2] Stopping Backend API Server..." -ForegroundColor Yellow
$pythonProcesses = Get-Process python -ErrorAction SilentlyContinue
if ($pythonProcesses) {
    $pythonProcesses | Where-Object { $_.MainWindowTitle -like "*Backend*" -or $_.CommandLine -like "*api_server*" } | Stop-Process -Force -ErrorAction SilentlyContinue
    Write-Host "Backend stopped." -ForegroundColor Green
} else {
    Write-Host "No backend process found." -ForegroundColor Gray
}

# Stop Node processes (Frontend)
Write-Host "[2/2] Stopping Frontend Dev Server..." -ForegroundColor Yellow
$nodeProcesses = Get-Process node -ErrorAction SilentlyContinue
if ($nodeProcesses) {
    $nodeProcesses | Where-Object { $_.MainWindowTitle -like "*Frontend*" } | Stop-Process -Force -ErrorAction SilentlyContinue
    Write-Host "Frontend stopped." -ForegroundColor Green
} else {
    Write-Host "No frontend process found." -ForegroundColor Gray
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Services Stopped Successfully!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Gr