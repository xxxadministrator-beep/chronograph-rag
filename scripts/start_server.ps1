$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

# Activate Intel Arc iGPU Vulkan acceleration (8.8 GiB VRAM) & point to existing Ollama models cache
$env:OLLAMA_MODELS = "$env:USERPROFILE\.ollama\models"
$env:OLLAMA_IGPU_ENABLE = "1"

if (-not (Get-Process -Name "ollama" -ErrorAction SilentlyContinue)) {
    Write-Host "[1/2] Starting local Ollama daemon with Intel Arc Vulkan GPU acceleration..." -ForegroundColor Cyan
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
}

Write-Host "[2/2] Launching ChronoGraph-RAG Workbench at http://127.0.0.1:8000 ..." -ForegroundColor Green
& "$ProjectRoot\.venv\Scripts\python.exe" -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
