# Start the full Legal Deposition Simulator stack (Windows PowerShell).
#
# Launches:
#   1. Docker Compose (API + Weaviate)
#   2. llama-server on the host (direct GPU access)
#
# Usage: .\scripts\start_all.ps1
# Stop:  Ctrl+C

$ErrorActionPreference = "Stop"

$ModelPath = "serving\models\qwen3.5-4b-q4_k_m.gguf"
$LlmPort = 8000
$ApiPort = 8080
$WeaviatePort = 8090

$LlamaProcess = $null

# ── Cleanup on exit ──────────────────────────────────────────────────────

function Stop-All {
    Write-Host ""
    Write-Host "Shutting down..."

    if ($LlamaProcess -and -not $LlamaProcess.HasExited) {
        Write-Host "  Stopping llama-server (PID: $($LlamaProcess.Id))..."
        Stop-Process -Id $LlamaProcess.Id -Force -ErrorAction SilentlyContinue
    }

    Write-Host "  Stopping Docker Compose..."
    docker compose down 2>$null

    Write-Host "All services stopped."
}

# Register cleanup
Register-EngineEvent PowerShell.Exiting -Action { Stop-All } | Out-Null

try {

# ── Prerequisite checks ─────────────────────────────────────────────────

Write-Host "=== Legal Deposition Simulator - Start All ==="
Write-Host ""
Write-Host "Checking prerequisites..."

# Docker
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] docker not found. Install Docker Desktop." -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] docker"

# Docker Compose
$composeCheck = docker compose version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] docker compose not available." -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] docker compose"

# llama-server
if (-not (Get-Command llama-server -ErrorAction SilentlyContinue)) {
    Write-Host "[ERROR] llama-server not found in PATH." -ForegroundColor Red
    Write-Host "  Build llama.cpp with CUDA: https://github.com/ggerganov/llama.cpp#build"
    exit 1
}
Write-Host "  [OK] llama-server"

# CUDA backend library (required for GPU offload)
$LlamaExe = (Get-Command llama-server).Source
$LlamaDir = Split-Path $LlamaExe -Parent
$CudaDll = Join-Path $LlamaDir "ggml-cuda.dll"
if (Test-Path $CudaDll) {
    Write-Host "  [OK] CUDA backend ($LlamaDir)"
} else {
    Write-Host "  [WARN] ggml-cuda.dll not found in $LlamaDir" -ForegroundColor Yellow
    Write-Host "         Model will fall back to CPU (~5x slower)."
    Write-Host "         Rebuild llama.cpp with: cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release"
}

# Model file
if (-not (Test-Path $ModelPath)) {
    Write-Host "[ERROR] Model not found: $ModelPath" -ForegroundColor Red
    Write-Host "  Download: bash serving/download_model.sh"
    exit 1
}
Write-Host "  [OK] model file"

# .env
if (-not (Test-Path ".env")) {
    Write-Host "[WARN] .env not found. Copying from .env.example..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
}
Write-Host "  [OK] .env"

Write-Host ""

# ── Start Docker Compose ────────────────────────────────────────────────

Write-Host "Starting Docker Compose (API + Weaviate)..."
docker compose up -d --build

# ── Start llama-server ──────────────────────────────────────────────────

Write-Host ""
Write-Host "Starting llama-server..."
$LlamaProcess = Start-Process -FilePath "llama-server" -ArgumentList @(
    "--model", $ModelPath,
    "--host", "0.0.0.0",
    "--port", $LlmPort,
    "--n-gpu-layers", "999",
    "--ctx-size", "2048",
    "--threads", "4",
    "--flash-attn"
) -PassThru -NoNewWindow

Write-Host "  llama-server PID: $($LlamaProcess.Id)"

# ── Wait for health checks ──────────────────────────────────────────────

Write-Host ""
Write-Host "Waiting for services..."

function Wait-ForService {
    param([string]$Name, [string]$Url, [int]$MaxAttempts = 30)

    for ($i = 1; $i -le $MaxAttempts; $i++) {
        try {
            $null = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            Write-Host "  [OK] $Name ready"
            return $true
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    Write-Host "  [FAIL] $Name did not start within ${MaxAttempts}s" -ForegroundColor Red
    return $false
}

Wait-ForService "llama-server  :$LlmPort" "http://localhost:$LlmPort/health"
Wait-ForService "Weaviate      :$WeaviatePort" "http://localhost:$WeaviatePort/v1/.well-known/ready"
Wait-ForService "FastAPI       :$ApiPort" "http://localhost:$ApiPort/health"

# ── Status summary ───────────────────────────────────────────────────────

Write-Host ""
Write-Host "=========================================="
Write-Host "  All services running"
Write-Host "=========================================="
Write-Host ""
Write-Host "  llama-server (LLM):  http://localhost:$LlmPort/v1"
Write-Host "  FastAPI (API):       http://localhost:$ApiPort"
Write-Host "  Weaviate (vectors):  http://localhost:$WeaviatePort"
Write-Host ""
Write-Host "  Health check:  curl http://localhost:$ApiPort/health"
Write-Host "  Run demo:      python scripts/demo.py"
Write-Host ""
Write-Host "  Press Ctrl+C to stop all services."
Write-Host ""

# Wait for llama-server (keeps script alive)
$LlamaProcess.WaitForExit()

} finally {
    Stop-All
}
