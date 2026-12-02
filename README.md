# Citation intent: experiments and measurement diagnostics

Code for grouped eight-class citation-intent classification with SciBERT, CCRO
concatenation, gated CCRO, and a matched gated lexical control. This folder
contains source code, tests, configuration, the 611-rule dictionary, an
output-cleared notebook, and scripts for analysis and publication figures.

The annotated dataset, trained models, caches, experiment outputs, manuscript,
reviewer correspondence, and machine-specific environment records are excluded.

## Install

Use Python 3.10 for the recorded study environment. From this folder on Windows:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r environment/requirements-local-gpu.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev,analysis,notebook]"
```

`pyproject.toml` declares the core package and optional analysis, notebook, and
test dependencies. The CUDA requirements file records the minimal study versions.
Training requires an NVIDIA
CUDA GPU and refuses silent CPU fallback; CPU-only unit tests do not require the
dataset or pretrained model downloads.

## Prepare inputs and the encoder

Supply `data/raw/citation_consensus.csv` as described in [data/README.md](data/README.md).
Download the model into this checkout's own ignored cache before using the offline
launchers:

```powershell
.\.venv\Scripts\python.exe scripts/download_model.py
.\.venv\Scripts\python.exe -m citation_intent validate
.\.venv\Scripts\python.exe -m citation_intent prepare-data
.\.venv\Scripts\python.exe -m citation_intent make-splits
```

The helper fetches config/tokenizer files and the safetensors revision pinned in
`configs/confirmatory/core.toml`. Experiment launchers then use that local cache
offline. Do not replace the fixed dictionary or supplied labels during a run.

## Run

```powershell
.\scripts\run_tests.ps1 -PythonExe .\.venv\Scripts\python.exe
.\scripts\run_local_experiments.ps1 -PythonExe .\.venv\Scripts\python.exe -PreflightOnly
.\scripts\run_local_experiments.ps1 -PythonExe .\.venv\Scripts\python.exe
```

Preflight checks the actual GPU and performs a model forward/backward check.
The final command starts/resumes the full experiment suite; it is not a quick
smoke test. The notebook defaults to `RUN_FULL_SUITE = False`. Its optional
server is installed with `scripts/setup_notebook.ps1` and opened with
`scripts/open_local_notebook.ps1`, using the same `-PythonExe` argument.

Recovery saves every 40 training minutes at an accumulation boundary and at
stage completion. Runs, checkpoints, reports and model downloads are ignored by
Git. The full design is documented in [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Analyze existing results

These scripts consume completed local artifacts; they do not include study data:

- `scripts/analyze_classwise.py`: the full exploratory class-wise comparison family.
- `scripts/check_ccro_low_cost.py`: held-out two-repetition probability averaging.
- `scripts/run_frozen_ccro_probe.py`: the separate frozen-encoder experiment.
- `scripts/analyze_citation_profiles.py`: observed citation counts, profiles and rankings.
- `scripts/recompute_ccro_attributions.py`: verified fixed-checkpoint attribution.
- `analysis/analyze_saved_results.py`: confusion matrices, count decomposition,
  direct dictionary coverage, matched-cohort pooling, paper distributions and
  cases, model agreement, text/label consistency, and checkpoint size counts.
- `analysis/render_retrospective_results.py`: figures and tables from those CSVs.
- `analysis/prepare_evidence.py` and `analysis/create_publication_figures.py`:
  the main tables and figures from the study's saved reports.

The study-specific audit requires the original report identity and completed artifacts.
Some analysis steps need annotation metadata at the ignored path
`docs/annotation_provenance_author_statement.json`. Supply the original metadata
for exact reproduction, or use the adjacent example to document a different
dataset honestly. The example is not annotation evidence.

Plotting uses Matplotlib's bundled DejaVu Sans font so no proprietary font files
are needed. `pdftoppm` (Poppler, supplied by the author's LaTeX installation) is
needed for the publication-figure preview checks. Generated files under
`analysis/evidence`, `analysis/tables`, `analysis/working`, and `analysis/figures`
are ignored; the master style JSON is intentionally retained.

See [docs/ATTRIBUTIONS.md](docs/ATTRIBUTIONS.md) for the distinction between
training-time midpoint diagnostics and numerically verified attributions.

## Dictionary and publication metadata

`resources/ccro/dictionary.csv`, `ontology_mapping.csv`, and
`dictionary_provenance.csv` are copied unchanged. Per-rule historical provenance
is incomplete; no construction or independence claim is supplied by the code.
Git attributes preserve raw file bytes, including dictionary line endings, so
committing and checking out the source does not alter the frozen integrity hashes.
No software or dictionary license has been assigned in this prepared folder.
