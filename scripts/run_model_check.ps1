# Замер моделей на CPU одной командой (Windows PowerShell).
# Нужно: Python 3.11+ и запущенная Ollama (https://ollama.com/download).
#
# Из корня репозитория:
#   powershell -ExecutionPolicy Bypass -File scripts\run_model_check.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_model_check.ps1 -Big   # + qwen2.5:14b (~9 ГБ)
#
# Скрипт сам создаст .venv, поставит зависимости, скачает недостающие модели и сохранит
# отчёт в experiments\model_check_<дата>.md. Этот файл нужно прислать Владу.
param(
    [switch]$Big,
    [int]$Runs = 3
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    $candidate = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path $candidate) { $ollama = $candidate } else {
        Write-Host 'Ollama не найдена. Установите: https://ollama.com/download и запустите её.' -ForegroundColor Red
        exit 1
    }
}
try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 5 | Out-Null }
catch {
    Write-Host 'Ollama установлена, но не запущена. Запустите приложение Ollama и повторите.' -ForegroundColor Red
    exit 1
}

if (-not (Test-Path .venv)) {
    Write-Host 'Создаю .venv ...'
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt

$llm = @('qwen2.5:3b', 'qwen2.5:7b', 'qwen3:8b')
if ($Big) { $llm += 'qwen2.5:14b' }

$env:PYTHONIOENCODING = 'utf-8'
& .\.venv\Scripts\python.exe scripts\check_models.py --pull --runs $Runs --embed bge-m3 --llm $llm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$report = Get-ChildItem experiments\model_check_*.md | Sort-Object LastWriteTime | Select-Object -Last 1
Write-Host ''
Write-Host "Готово. Отчёт: $($report.FullName)" -ForegroundColor Green
Write-Host 'Пришлите этот файл Владу (или закоммитьте в свою ветку).'
