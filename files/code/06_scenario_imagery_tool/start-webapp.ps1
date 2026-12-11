# Start the development scenario imagery tool: check the API key, start server.py with the
# Python on PATH (the project's Python environment) and open the tool in the browser.
# Double-click start-webapp.cmd, or run this file from PowerShell.

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $env:IMAGE_API_KEY) {
    Write-Host 'IMAGE_API_KEY is not set: set it in the environment and start again.' -ForegroundColor Red
    exit 1
}
# server.py reads the key as OPENAI_API_KEY; OPENAI_BASE_URL is passed on only if it is set.
$env:OPENAI_API_KEY = $env:IMAGE_API_KEY
if ($env:OPENAI_BASE_URL) { Write-Host "image model endpoint: $env:OPENAI_BASE_URL" }

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Host 'python not found on PATH: activate the project''s Python environment first.' -ForegroundColor Red
    exit 1
}

$url = 'http://127.0.0.1:8000/tool'
Write-Host "starting on $url -- press Ctrl+C to stop" -ForegroundColor Cyan
Start-Process $url
& $python.Source (Join-Path $here 'server.py')
