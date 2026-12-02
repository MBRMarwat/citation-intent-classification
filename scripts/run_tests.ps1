param([string]$PythonExe)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
. (Join-Path $PSScriptRoot 'local_environment.ps1')
$experimentPython = Resolve-CitationPython -Requested $PythonExe
Set-Location -LiteralPath $projectRoot
Set-CitationEnvironment
New-Item -ItemType Directory -Path (Join-Path $projectRoot '.qa') -Force | Out-Null
$testRoot = Join-Path $projectRoot ('.qa\' + [guid]::NewGuid().ToString('N').Substring(0,8))
& $experimentPython -m pytest -q -p no:cacheprovider --basetemp $testRoot --junitxml=runs/revision/verification/tests.xml
exit $LASTEXITCODE
