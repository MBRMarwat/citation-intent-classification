param([string]$PythonExe, [switch]$PreflightOnly)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot 'local_environment.ps1')
$experimentPython = Resolve-CitationPython -Requested $PythonExe

Set-Location -LiteralPath $projectRoot
Set-CitationEnvironment
Write-Host "Experiment Python: $experimentPython"

if ($PreflightOnly) {
    & $experimentPython -m citation_intent preflight --config configs\confirmatory\core.toml
} else {
    & $experimentPython -m citation_intent local-suite --config configs\confirmatory\core.toml
}
exit $LASTEXITCODE

