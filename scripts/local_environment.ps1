function Resolve-CitationPython {
    param([string]$Requested)
    if ($Requested) {
        if (-not (Test-Path -LiteralPath $Requested -PathType Leaf)) {
            throw "Requested Python does not exist: $Requested"
        }
        return (Resolve-Path -LiteralPath $Requested).Path
    }
    $candidates = @(
        $env:CITATION_PYTHON,
        (Join-Path $projectRoot '.venv\Scripts\python.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Histo\environment\python.exe'),
        (Join-Path $env:USERPROFILE 'AppData\Local\Programs\Histo\environment\python.exe'),
        (Join-Path $env:USERPROFILE 'miniconda3\envs\histo\python.exe'),
        (Join-Path $env:USERPROFILE 'anaconda3\envs\histo\python.exe')
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    throw 'No experiment Python found. Pass -PythonExe or set CITATION_PYTHON to its full path.'
}

function Set-CitationEnvironment {
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    $env:HF_HOME = Join-Path $projectRoot 'artifacts\huggingface'
    $env:HF_HUB_OFFLINE = '1'
    $env:TOKENIZERS_PARALLELISM = 'false'
    $env:PYTHONUNBUFFERED = '1'
}
