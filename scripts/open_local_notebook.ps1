param([string]$PythonExe, [switch]$CheckOnly, [switch]$NoBrowser, [int]$Port = 8888)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
. (Join-Path $PSScriptRoot 'local_environment.ps1')
$experimentPython = Resolve-CitationPython -Requested $PythonExe
$notebook = Join-Path $projectRoot "Citation_Intent_Local_Experiments.ipynb"

if (-not (Test-Path -LiteralPath $notebook)) {
    throw "The local experiment notebook was not found: $notebook"
}

Set-Location -LiteralPath $projectRoot
Set-CitationEnvironment
$notebookRuntime = Join-Path $projectRoot 'artifacts\notebook_runtime'
if (-not (Test-Path -LiteralPath (Join-Path $notebookRuntime 'notebook\__main__.py'))) {
    throw 'Install the project-local notebook server first: .\scripts\setup_notebook.ps1'
}
$kernelRoot = Join-Path $projectRoot 'artifacts\jupyter\kernels\citation-intent'
New-Item -ItemType Directory -Path $kernelRoot -Force | Out-Null
$kernelSpec = @{
    argv = @($experimentPython, '-m', 'ipykernel_launcher', '-f', '{connection_file}')
    display_name = 'Citation Intent (local GPU)'
    language = 'python'
    env = @{ PYTHONPATH = (Join-Path $projectRoot 'src') }
}
$kernelJson = $kernelSpec | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText((Join-Path $kernelRoot 'kernel.json'), $kernelJson)
$env:JUPYTER_PATH = (Join-Path $projectRoot 'artifacts\jupyter') +
    [System.IO.Path]::PathSeparator + (Join-Path $notebookRuntime 'share\jupyter')
$env:JUPYTER_RUNTIME_DIR = Join-Path $projectRoot 'artifacts\jupyter\runtime'
$env:JUPYTER_CONFIG_DIR = Join-Path $projectRoot 'artifacts\jupyter\config'
$env:JUPYTERLAB_DIR = Join-Path $notebookRuntime 'share\jupyter\lab'
$env:PYTHONPATH = $notebookRuntime + [System.IO.Path]::PathSeparator + $env:PYTHONPATH

if ($CheckOnly) {
    & $experimentPython -m notebook --version
    if ($LASTEXITCODE -ne 0) { throw 'Notebook runtime check failed.' }
    & $experimentPython -c "from jupyter_client.kernelspec import KernelSpecManager; k=KernelSpecManager().get_kernel_spec('citation-intent'); print('Experiment kernel:', k.argv[0])"
} elseif ($NoBrowser) {
    & $experimentPython -m notebook --no-browser --port=$Port $notebook
} else {
    & $experimentPython -m notebook --port=$Port $notebook
}
exit $LASTEXITCODE

