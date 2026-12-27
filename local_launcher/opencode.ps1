param(
    [ValidateSet('apply', 'restore')][string]$Action = 'apply',
    [int]$Port = 8787,
    [int]$ApiPort = 8788,
    [string]$Python = '',
    [string]$DataDir = ''
)
$ErrorActionPreference = 'Stop'
$launcherDir = $PSScriptRoot
if (-not $DataDir) { $DataDir = Join-Path (Split-Path $launcherDir -Parent) 'work/local-launcher/data' }
if (-not $Python) {
    $bundledPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $Python = $bundledPython }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if (-not (Test-Path -LiteralPath (Join-Path $DataDir 'launcher.sqlite3'))) {
    throw 'Start Llama Desk once to initialize its data directory.'
}
& $Python -X utf8 (Join-Path $launcherDir 'opencode_config.py') $Action --data-dir $DataDir --admin-url "http://127.0.0.1:$Port" --api-url "http://127.0.0.1:$ApiPort/v1"
if ($LASTEXITCODE -ne 0) { throw 'OpenCode configuration action failed.' }
