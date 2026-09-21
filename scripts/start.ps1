param([int]$Port = 8765, [string]$LlmEnvFile = '')
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = Join-Path $ProjectRoot '.cache/huggingface'
$env:UV_CACHE_DIR = Join-Path $ProjectRoot '.cache/uv'
$TaskTemp = Join-Path $ProjectRoot '.cache/tmp'
New-Item -ItemType Directory -Path $TaskTemp -Force | Out-Null
$env:TEMP = $TaskTemp
$env:TMP = $TaskTemp
$PythonPath = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw 'Python environment missing. Follow the setup instructions in README.md.'
}
if ($Port -lt 1 -or $Port -gt 65535) { throw 'Port must be between 1 and 65535.' }
$ExistingService = $null
try { $ExistingService = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2 } catch {}
if ($ExistingService.service -eq 'campus-rag') {
    Write-Host "Campus RAG is already running: http://127.0.0.1:$Port"
    exit 0
}
Write-Host "Campus RAG: http://127.0.0.1:$Port (Ctrl+C to stop)"
$ConfigPath = Join-Path $ProjectRoot 'config/local.json'
if (Test-Path -LiteralPath $ConfigPath) {
    $Provider = (Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json).generation_provider
    $ModelScript = Join-Path (Split-Path -Parent $ProjectRoot) 'papertrail/scripts/start-local-model.ps1'
    if ($Provider -eq 'ollama' -and (Test-Path -LiteralPath $ModelScript)) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $ModelScript
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
# Optional local credentials: process environment only; never print or commit them.
if ($LlmEnvFile) {
    foreach ($line in Get-Content -LiteralPath $LlmEnvFile) {
        if ($line -match '^LITELLM_MASTER_KEY=(.+)$') { $env:RAG_LLM_API_KEY = $Matches[1].Trim() }
        if ($line -match '^RAG_LLM_API_KEY=(.+)$') { $env:RAG_LLM_API_KEY = $Matches[1].Trim() }
    }
}
& $PythonPath -m campus_rag serve --port $Port
exit $LASTEXITCODE
