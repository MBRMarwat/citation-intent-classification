param([string]$PythonExe)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $PSScriptRoot 'local_environment.ps1')
$experimentPython = Resolve-CitationPython -Requested $PythonExe
$notebookRuntime = Join-Path $projectRoot 'artifacts\notebook_runtime'

# Server packages are installed only within this project, not into the training environment.
$notebookLock = Join-Path $projectRoot 'environment\requirements-notebook.txt'
if (Test-Path -LiteralPath $notebookLock) {
    & $experimentPython -m pip install --upgrade --target $notebookRuntime -r $notebookLock
} else {
    & $experimentPython -m pip install --target $notebookRuntime 'notebook>=7,<8'
}
if ($LASTEXITCODE -ne 0) { throw 'Project-local notebook installation failed.' }
Write-Host 'Notebook runtime installed. Run scripts\open_local_notebook.ps1.'
