param(
    [int]$Port = 8787,
    [int]$ApiPort = 8788,
    [string]$ApiHost = '127.0.0.1',
    [string]$Python = '',
    [string]$DataDir = '',
    [switch]$Stop
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $bundledPython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundledPython) { $Python = $bundledPython }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$launcherArgs = @((Join-Path $PSScriptRoot 'app.py'), '--port', $Port, '--api-host', $ApiHost, '--api-port', $ApiPort)
if ($Stop) { $launcherArgs += '--stop' } else { $launcherArgs += '--open' }
if ($DataDir) { $launcherArgs += @('--data-dir', $DataDir) }
& $Python @launcherArgs
exit $LASTEXITCODE
